//! S5-U1 (physics only) DFT+U building blocks for ultrasoft and PAW datasets
//! (ticket USPP-PAW-DFTU, assessment `docs/roadmap/uspp-paw-dftu-assessment.md`
//! sections 2.1, 2.3, 2.6 and 2.7).
//!
//! With the overlap `S = 1 + B Q B^H` (`B` the plane-wave projector columns of
//! every augmented atom, `Q` block diagonal, real symmetric per atom) the
//! QE-style S-weighted Hubbard projections are `p = Phi^H S psi = (S Phi)^H psi`
//! (Cococcioni and de Gironcoli, PRB 71, 035105 (2005); Timrov et al., PRB 102,
//! 235159 (2020)). This module supplies:
//!
//! - [`AugmentedMetric`]: `S x` and the explicit derivative `dS x` for a moved
//!   projector table (`dS = dB Q B^H + B Q dB^H`, every augmented atom, also a
//!   non-Hubbard neighbour);
//! - [`hubbard_columns_with_metric`]: atomic or S-metric Loewdin columns
//!   `Phi~ = Phi O^{-1/2}`, `O = Phi^H S Phi` over the full AO set, with the
//!   operator columns `S Phi~` and the diagnostic `max |Phi~^H S Phi~ - 1|`;
//! - [`projector_derivative_with_metric`]: `d(S Phi~)` from the AO motion
//!   (`S dPhi`), the overlap motion (`dS Phi`) and, for ortho-atomic, the
//!   Loewdin term with `dO = dPhi^H S Phi + Phi^H dS Phi + Phi^H S dPhi`
//!   (the existing [`super::forces::inverse_sqrt_derivative`]);
//! - [`generalized_radial_norm_squared`]: the generalized radial norm of a
//!   `PP_CHI` channel `int chi^2 dr + sum_ij <chi|beta_i> q_ij <beta_j|chi>`
//!   (same-`l` pairs) with `q_ij = int Q_ij^{L=0} dr` from the file's `Q(r)`,
//!   the convention of [`crate::uspp::UsppSpeciesTables`].
//!
//! Nothing here is reached by the engine yet (engine wiring and every guard
//! G-a to G-h stay unchanged). With `Q = 0` every routine reproduces the
//! norm-conserving routine bit for bit ([`AugmentedMetric::apply`] returns a
//! copy, [`hubbard_columns_with_metric`] repeats the operations of
//! [`super::projectors::hubbard_columns`]). No I/O, serde or logging.
use super::{
    CHI_NORM_TOLERANCE, HubbardError, MAX_L, ProjectorKind, SINGULAR_TOLERANCE,
    forces::{atomic_displacement, inverse_sqrt_derivative},
    invalid, numerical,
    projectors::{radial_norm_squared, validate_hubbard_channel},
};
use dft_numerics::linalg::{ComplexMatrix, MatrixOp, gemm, hermitian_eigh};
use dft_upf::Pseudopotential;
use num_complex::Complex64 as C;

fn finite(a: &ComplexMatrix) -> Result<(), HubbardError> {
    a.validate_finite().map_err(numerical)
}

/// `S = 1 + B Q B^H` on the rows of one k point. `B` holds the projector
/// columns of every augmented atom in block order; block `a` has
/// `channels[a]` columns, belongs to input atom `atoms[a]` and couples through
/// the real symmetric row-major `q_blocks[a]`.
#[derive(Clone, Debug)]
pub struct AugmentedMetric {
    beta: ComplexMatrix,
    channels: Vec<usize>,
    atoms: Vec<usize>,
    q_blocks: Vec<Vec<f64>>,
    trivial: bool,
}
impl AugmentedMetric {
    pub fn new(
        beta: ComplexMatrix,
        channels: &[usize],
        atoms: &[usize],
        q_blocks: Vec<Vec<f64>>,
    ) -> Result<Self, HubbardError> {
        if channels.len() != atoms.len()
            || channels.len() != q_blocks.len()
            || channels.iter().sum::<usize>() != beta.cols()
        {
            return Err(invalid(
                "augmented metric: blocks, atoms or projector columns",
            ));
        }
        finite(&beta)?;
        for (&n, q) in channels.iter().zip(&q_blocks) {
            if q.len() != n * n || q.iter().any(|v| !v.is_finite()) {
                return Err(invalid("augmented metric: q block shape or nonfinite"));
            }
            for i in 0..n {
                for j in 0..i {
                    if q[i * n + j] != q[j * n + i] {
                        return Err(invalid("augmented metric: q block not exactly symmetric"));
                    }
                }
            }
        }
        let trivial = q_blocks.iter().flatten().all(|&v| v == 0.);
        Ok(Self {
            beta,
            channels: channels.to_vec(),
            atoms: atoms.to_vec(),
            q_blocks,
            trivial,
        })
    }
    pub fn rows(&self) -> usize {
        self.beta.rows()
    }
    pub fn projector_count(&self) -> usize {
        self.beta.cols()
    }
    pub fn beta(&self) -> &ComplexMatrix {
        &self.beta
    }
    pub fn channels(&self) -> &[usize] {
        &self.channels
    }
    pub fn atoms(&self) -> &[usize] {
        &self.atoms
    }
    pub fn q_blocks(&self) -> &[Vec<f64>] {
        &self.q_blocks
    }
    /// Every `q` entry is exactly zero (`S = 1`, the norm-conserving metric).
    pub fn is_trivial(&self) -> bool {
        self.trivial
    }
    /// Input atom of every projector column (for displacement derivatives).
    pub fn column_atoms(&self) -> Vec<usize> {
        self.channels
            .iter()
            .zip(&self.atoms)
            .flat_map(|(&n, &a)| std::iter::repeat_n(a, n))
            .collect()
    }
    /// `out = Q y` block by block, exact zero couplings skipped.
    fn couple(&self, y: &ComplexMatrix) -> Result<ComplexMatrix, HubbardError> {
        let mut out = ComplexMatrix::zeros(y.rows(), y.cols()).map_err(numerical)?;
        for band in 0..y.cols() {
            let mut offset = 0;
            for (&n, q) in self.channels.iter().zip(&self.q_blocks) {
                for i in 0..n {
                    let mut sum = C::default();
                    for j in 0..n {
                        let v = q[i * n + j];
                        if v != 0. {
                            sum += v * y[(offset + j, band)];
                        }
                    }
                    out[(offset + i, band)] = sum;
                }
                offset += n;
            }
        }
        Ok(out)
    }
    fn check_rows(&self, x: &ComplexMatrix) -> Result<(), HubbardError> {
        if x.rows() != self.rows() {
            return Err(invalid("augmented metric: row count"));
        }
        finite(x)
    }
    /// `S x`. A trivial metric returns an exact copy of `x` (bit identity of
    /// the `Q = 0` reduction).
    pub fn apply(&self, x: &ComplexMatrix) -> Result<ComplexMatrix, HubbardError> {
        self.check_rows(x)?;
        let mut out = x.clone();
        if self.trivial || self.projector_count() == 0 || x.cols() == 0 {
            return Ok(out);
        }
        let p = gemm(&self.beta, MatrixOp::Adjoint, x, MatrixOp::Identity).map_err(numerical)?;
        let qp = self.couple(&p)?;
        let back =
            gemm(&self.beta, MatrixOp::Identity, &qp, MatrixOp::Identity).map_err(numerical)?;
        for (a, b) in out.as_mut_slice().iter_mut().zip(back.as_slice()) {
            *a += b;
        }
        finite(&out)?;
        Ok(out)
    }
    /// `dS x = dB Q B^H x + B Q dB^H x` for the derivative `dB` of the
    /// projector table along one parameter (frozen `Q`).
    pub fn apply_derivative(
        &self,
        dbeta: &ComplexMatrix,
        x: &ComplexMatrix,
    ) -> Result<ComplexMatrix, HubbardError> {
        self.check_rows(x)?;
        if dbeta.rows() != self.rows() || dbeta.cols() != self.projector_count() {
            return Err(invalid("augmented metric: projector derivative shape"));
        }
        finite(dbeta)?;
        let mut out = ComplexMatrix::zeros(x.rows(), x.cols()).map_err(numerical)?;
        if self.trivial || self.projector_count() == 0 || x.cols() == 0 {
            return Ok(out);
        }
        let p = gemm(&self.beta, MatrixOp::Adjoint, x, MatrixOp::Identity).map_err(numerical)?;
        let dp = gemm(dbeta, MatrixOp::Adjoint, x, MatrixOp::Identity).map_err(numerical)?;
        let first = gemm(
            dbeta,
            MatrixOp::Identity,
            &self.couple(&p)?,
            MatrixOp::Identity,
        )
        .map_err(numerical)?;
        let second = gemm(
            &self.beta,
            MatrixOp::Identity,
            &self.couple(&dp)?,
            MatrixOp::Identity,
        )
        .map_err(numerical)?;
        for ((o, a), b) in out
            .as_mut_slice()
            .iter_mut()
            .zip(first.as_slice())
            .zip(second.as_slice())
        {
            *o = a + b;
        }
        finite(&out)?;
        Ok(out)
    }
    /// `dB/dtau_{atom, axis}` of the projector table (`-i (k+G)_axis` on the
    /// columns of `atom`, zero elsewhere); `momenta` are the rows' `k + G`.
    pub fn displacement(
        &self,
        momenta: &[[f64; 3]],
        atom: usize,
        axis: usize,
    ) -> Result<ComplexMatrix, HubbardError> {
        atomic_displacement(&self.beta, momenta, &self.column_atoms(), atom, axis)
    }
}

/// Hubbard columns at one k with the S metric.
#[derive(Clone, Debug)]
pub struct MetricProjectorColumns {
    /// `Phi~` on the Hubbard subset (`N_pw x N_hub`).
    pub columns: ComplexMatrix,
    /// `S Phi~`: the operator columns, `p = (S Phi~)^H psi`.
    pub s_columns: ComplexMatrix,
    /// Smallest eigenvalue of `O = Phi^H S Phi` (ortho-atomic; `NaN` for atomic).
    pub min_overlap_eigenvalue: f64,
    /// `max |Phi~^H S Phi~ - 1|` on the Hubbard subset (ortho-atomic gate;
    /// for atomic the reported S-non-orthogonality).
    pub orthonormality_defect: f64,
}

fn select(a: &ComplexMatrix, hubbard: &[usize]) -> Result<ComplexMatrix, HubbardError> {
    let mut out = ComplexMatrix::zeros(a.rows(), hubbard.len()).map_err(numerical)?;
    for (j, &c) in hubbard.iter().enumerate() {
        out.column_mut(j).copy_from_slice(a.column(c));
    }
    Ok(out)
}

fn hermitize(o: &mut ComplexMatrix) {
    let n = o.rows();
    for j in 0..n {
        o[(j, j)] = C::new(o[(j, j)].re, 0.);
        for i in 0..j {
            let average = (o[(i, j)] + o[(j, i)].conj()) * 0.5;
            o[(i, j)] = average;
            o[(j, i)] = average.conj();
        }
    }
}

/// Atomic or S-metric Loewdin Hubbard columns. `ao` is the full AO matrix
/// `Phi`, `s_ao = S Phi` ([`AugmentedMetric::apply`]); `hubbard` indexes the
/// Hubbard columns. The operations are those of
/// [`super::projectors::hubbard_columns`] with `Phi^H Phi` replaced by
/// `Phi^H (S Phi)`, so `s_ao == ao` gives the same bits.
pub fn hubbard_columns_with_metric(
    ao: &ComplexMatrix,
    s_ao: &ComplexMatrix,
    hubbard: &[usize],
    kind: ProjectorKind,
    k: usize,
) -> Result<MetricProjectorColumns, HubbardError> {
    let n_ao = ao.cols();
    if s_ao.rows() != ao.rows() || s_ao.cols() != n_ao {
        return Err(invalid("S-weighted AO matrix shape"));
    }
    if hubbard.iter().any(|&c| c >= n_ao) {
        return Err(invalid("Hubbard column outside the AO set"));
    }
    let mut min_overlap_eigenvalue = f64::NAN;
    let (columns, s_columns) = match kind {
        ProjectorKind::Atomic => (select(ao, hubbard)?, select(s_ao, hubbard)?),
        ProjectorKind::OrthoAtomic => {
            let mut o = gemm(ao, MatrixOp::Adjoint, s_ao, MatrixOp::Identity).map_err(numerical)?;
            hermitize(&mut o);
            let (lambda, w) = hermitian_eigh(&o).map_err(numerical)?;
            let min = lambda.first().copied().unwrap_or(f64::INFINITY);
            min_overlap_eigenvalue = min;
            if min.is_nan() || min <= SINGULAR_TOLERANCE {
                return Err(HubbardError::Singular {
                    k,
                    min_eigenvalue: min,
                });
            }
            // X[:, H] = W diag(lambda^-1/2) W^H[:, H]; Phi~_H = Phi X[:, H].
            let mut scaled = ComplexMatrix::zeros(n_ao, hubbard.len()).map_err(numerical)?;
            for (j, &c) in hubbard.iter().enumerate() {
                for a in 0..n_ao {
                    scaled[(a, j)] = w[(c, a)].conj() / lambda[a].sqrt();
                }
            }
            let x = gemm(&w, MatrixOp::Identity, &scaled, MatrixOp::Identity).map_err(numerical)?;
            (
                gemm(ao, MatrixOp::Identity, &x, MatrixOp::Identity).map_err(numerical)?,
                gemm(s_ao, MatrixOp::Identity, &x, MatrixOp::Identity).map_err(numerical)?,
            )
        }
    };
    let overlap =
        gemm(&columns, MatrixOp::Adjoint, &s_columns, MatrixOp::Identity).map_err(numerical)?;
    let mut defect = 0_f64;
    for j in 0..hubbard.len() {
        for i in 0..hubbard.len() {
            let target = if i == j { 1. } else { 0. };
            defect = defect.max((overlap[(i, j)] - target).norm());
        }
    }
    Ok(MetricProjectorColumns {
        columns,
        s_columns,
        min_overlap_eigenvalue,
        orthonormality_defect: defect,
    })
}

/// Derivatives of the Hubbard columns along one parameter.
#[derive(Clone, Debug)]
pub struct MetricProjectorDerivative {
    /// `dPhi~` on the Hubbard subset.
    pub columns: ComplexMatrix,
    /// `d(S Phi~)` on the Hubbard subset: `dp = d(S Phi~)^H psi` at fixed
    /// `psi`, to be contracted by [`super::forces::energy_derivative`].
    pub s_columns: ComplexMatrix,
}

/// Explicit derivative of the S-weighted Hubbard columns. `dao` is the
/// derivative of the raw full AO matrix (e.g.
/// [`super::forces::atomic_displacement`]); `dbeta` that of the projector
/// table ([`AugmentedMetric::displacement`]; `None` when no augmented
/// projector moves). Includes `S dPhi`, `dS Phi` for every augmented atom and,
/// for ortho-atomic, the Loewdin term of the full AO set with
/// `dO = dPhi^H S Phi + Phi^H (dS Phi + S dPhi)`.
pub fn projector_derivative_with_metric(
    metric: &AugmentedMetric,
    dbeta: Option<&ComplexMatrix>,
    ao: &ComplexMatrix,
    dao: &ComplexMatrix,
    selected: &[usize],
    kind: ProjectorKind,
    k: usize,
) -> Result<MetricProjectorDerivative, HubbardError> {
    if ao.rows() != metric.rows()
        || dao.rows() != ao.rows()
        || dao.cols() != ao.cols()
        || selected.iter().any(|&j| j >= ao.cols())
    {
        return Err(invalid(
            "S-weighted Hubbard projector derivative dimensions",
        ));
    }
    finite(ao)?;
    finite(dao)?;
    let s_ao = metric.apply(ao)?;
    let mut d_s_ao = metric.apply(dao)?;
    if let Some(db) = dbeta.filter(|_| !metric.is_trivial()) {
        let ds_ao = metric.apply_derivative(db, ao)?;
        for (a, b) in d_s_ao.as_mut_slice().iter_mut().zip(ds_ao.as_slice()) {
            *a += b;
        }
    }
    match kind {
        ProjectorKind::Atomic => Ok(MetricProjectorDerivative {
            columns: select(dao, selected)?,
            s_columns: select(&d_s_ao, selected)?,
        }),
        ProjectorKind::OrthoAtomic => {
            let mut o =
                gemm(ao, MatrixOp::Adjoint, &s_ao, MatrixOp::Identity).map_err(numerical)?;
            hermitize(&mut o);
            let mut doverlap =
                gemm(dao, MatrixOp::Adjoint, &s_ao, MatrixOp::Identity).map_err(numerical)?;
            let second =
                gemm(ao, MatrixOp::Adjoint, &d_s_ao, MatrixOp::Identity).map_err(numerical)?;
            for (a, b) in doverlap.as_mut_slice().iter_mut().zip(second.as_slice()) {
                *a += b;
            }
            hermitize(&mut doverlap);
            let (x, dx) = inverse_sqrt_derivative(&o, &doverlap, k)?;
            let combine = |d: &ComplexMatrix, base: &ComplexMatrix| {
                let mut first =
                    gemm(d, MatrixOp::Identity, &x, MatrixOp::Identity).map_err(numerical)?;
                let second =
                    gemm(base, MatrixOp::Identity, &dx, MatrixOp::Identity).map_err(numerical)?;
                for (a, b) in first.as_mut_slice().iter_mut().zip(second.as_slice()) {
                    *a += b;
                }
                finite(&first)?;
                select(&first, selected)
            };
            Ok(MetricProjectorDerivative {
                columns: combine(dao, ao)?,
                s_columns: combine(&d_s_ao, &s_ao)?,
            })
        }
    }
}

/// Plain and generalized radial norms of one `PP_CHI` channel.
#[derive(Clone, Debug, PartialEq)]
pub struct ChiNorm {
    pub channel: usize,
    pub l: usize,
    pub label: Option<String>,
    /// `int chi^2 dr` (the norm-conserving check of G-h).
    pub plain: f64,
    /// `sum_ij <chi|beta_i> q_ij <beta_j|chi>` over projectors with `l_i = l_j = l`
    /// (exactly 0 for a norm-conserving dataset).
    pub augmentation: f64,
    /// `plain + augmentation` (exactly `plain` for a norm-conserving dataset).
    pub generalized: f64,
    /// `<chi|beta_i> = int chi beta_i dr` per projector (0 for `l_i != l`).
    pub overlaps: Vec<f64>,
}
impl ChiNorm {
    /// Factor that turns AO columns built with the plain-norm scaling of
    /// [`super::projectors::atomic_orbital_columns`] into columns of unit
    /// generalized norm: `sqrt(plain / generalized)`, exactly 1 for a
    /// norm-conserving dataset.
    pub fn column_scale(&self) -> f64 {
        if self.augmentation == 0. {
            1.
        } else {
            (self.plain / self.generalized).sqrt()
        }
    }
}

/// `int chi^2 dr` and `<chi|S_atom|chi> = int chi^2 dr + sum_ij <chi|beta_i>
/// q_ij <beta_j|chi>` of channel `channel`. Projector samples beyond their
/// stored support are zero; both integrals use [`dft_upf::radial::RadialMesh::integrate`]
/// on the full mesh. `q_ij` as [`crate::uspp::UsppSpeciesTables`].
pub fn generalized_radial_norm_squared(
    pp: &Pseudopotential,
    channel: usize,
) -> Result<ChiNorm, HubbardError> {
    let wfc = pp
        .atomic_wavefunctions()
        .and_then(|w| w.get(channel))
        .ok_or_else(|| invalid(format!("PP_CHI channel {channel} missing")))?;
    let plain = radial_norm_squared(pp, channel)?;
    let np = pp.projectors().len();
    let mut out = ChiNorm {
        channel,
        l: wfc.l,
        label: wfc.label.clone(),
        plain,
        augmentation: 0.,
        generalized: plain,
        overlaps: vec![0.; np],
    };
    if pp.augmentation().is_none() {
        return Ok(out);
    }
    let tables = crate::uspp::UsppSpeciesTables::from_pseudopotential(pp).map_err(numerical)?;
    let points = pp.mesh().r().len();
    for (i, beta) in pp.projectors().iter().enumerate() {
        if beta.l() != wfc.l {
            continue;
        }
        let mut product = vec![0.; points];
        for ((p, a), b) in product
            .iter_mut()
            .zip(&wfc.radial_times_r)
            .zip(beta.radial_times_r())
        {
            *p = a * b;
        }
        out.overlaps[i] = pp.mesh().integrate(&product).map_err(numerical)?;
    }
    let mut augmentation = 0.;
    for i in 0..np {
        for j in 0..np {
            let q = tables.q_radial[i * np + j];
            if q != 0. && out.overlaps[i] != 0. && out.overlaps[j] != 0. {
                augmentation += out.overlaps[i] * q * out.overlaps[j];
            }
        }
    }
    if !augmentation.is_finite() {
        return Err(numerical("nonfinite PP_CHI augmentation norm"));
    }
    out.augmentation = augmentation;
    out.generalized = plain + augmentation;
    Ok(out)
}

/// Hubbard channel check with the metric of the dataset (proposed rule of
/// owner question Q2): norm-conserving datasets go through
/// [`validate_hubbard_channel`] unchanged (plain norm); augmented datasets
/// require the generalized norm within [`CHI_NORM_TOLERANCE`] of one (the same
/// tolerance, not relaxed). Returns the measured norms.
///
/// U0 data (`tests/reference/uspp-paw/dftu-u0-2026-12-14/`): every GBRV v1.x
/// ultrasoft channel passes (largest deviation 9.6e-8), every PSlibrary PAW
/// 3d channel probed fails (6.3e-6 to 2.7e-4), so PAW stays rejected here
/// until the owner decides the PAW normalization rule.
pub fn validate_hubbard_channel_with_metric(
    pp: &Pseudopotential,
    channel: usize,
    what: &str,
) -> Result<ChiNorm, HubbardError> {
    if pp.augmentation().is_none() {
        validate_hubbard_channel(pp, channel, what)?;
        return generalized_radial_norm_squared(pp, channel);
    }
    let wfcs = pp.atomic_wavefunctions().ok_or_else(|| {
        HubbardError::Capability(format!("{what}: dataset has no PP_PSWFC atomic orbitals"))
    })?;
    let wfc = wfcs
        .get(channel)
        .ok_or_else(|| HubbardError::Capability(format!("{what}: PP_CHI channel missing")))?;
    if wfc.l > MAX_L {
        return Err(HubbardError::Capability(format!(
            "{what}: l = {} > 3",
            wfc.l
        )));
    }
    let norm = generalized_radial_norm_squared(pp, channel)?;
    if !norm.generalized.is_finite() || (norm.generalized - 1.).abs() > CHI_NORM_TOLERANCE {
        return Err(HubbardError::Capability(format!(
            "{what}: generalized norm int chi^2 dr + sum <chi|beta> q <beta|chi> = {:.9} (plain {:.9}) differs from 1 by more than {CHI_NORM_TOLERANCE:e}",
            norm.generalized, norm.plain
        )));
    }
    Ok(norm)
}
