//! Atomic-orbital columns and Hubbard projectors at one k (design 3).
//!
//! AO columns are the ADR 0059 section 1 trial orbitals with identical
//! arithmetic (bit-equal to `dft_engine::response::subspace::
//! build_trial_matrix_at_k` for single-term orbitals, asserted by a
//! cross-test in the engine):
//!
//! ```text
//! g_{I,c,m}(k+G) = (-i)^l exp(-i (k+G).tau_I) Omega^{-1/2}
//!                  [4 pi int r chi_c(r) j_l(|k+G| r) dr] Y_lm(k+G)
//! ```
//!
//! with `chi_c` scaled once to unit radial norm (the input norm must already
//! be within [`super::CHI_NORM_TOLERANCE`] of one), real harmonics in the
//! order `m = -l..l`, and no renormalization inside the plane-wave sphere.
use super::{CHI_NORM_TOLERANCE, HubbardError, MAX_L, SINGULAR_TOLERANCE, invalid, numerical};
use dft_basis::PlaneWaveBasis;
use dft_numerics::linalg::{ComplexMatrix, MatrixOp, gemm, hermitian_eigh};
use dft_upf::{
    Pseudopotential,
    radial::{RadialEvenRule, projector_transform_with_rule, real_spherical_harmonic},
};
use num_complex::Complex64 as C;
use std::collections::BTreeMap;
use std::f64::consts::PI;

/// Projector type of the Hubbard model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ProjectorKind {
    /// Loewdin orthonormalization of the full AO set per k (default).
    #[default]
    OrthoAtomic,
    /// Raw atomic orbitals (eigenvalues of `n` may leave [0, 1]; reported).
    Atomic,
}
impl ProjectorKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::OrthoAtomic => "ortho-atomic",
            Self::Atomic => "atomic",
        }
    }
    /// Orthonormalization identifier of the projector fingerprint.
    pub fn orthonormalization(self) -> &'static str {
        match self {
            Self::OrthoAtomic => "loewdin-full-ao-set",
            Self::Atomic => "none",
        }
    }
}

/// One AO channel of one atom (all `2l + 1` real harmonics become columns).
#[derive(Clone, Copy)]
pub struct AoChannel<'a> {
    pub atom: usize,
    pub position_cartesian_bohr: [f64; 3],
    pub potential: &'a Pseudopotential,
    /// Index into the UPF `PP_PSWFC` channel list.
    pub channel: usize,
    pub l: usize,
}

/// `int chi^2 dr` of a UPF channel on its radial mesh.
pub fn radial_norm_squared(pp: &Pseudopotential, channel: usize) -> Result<f64, HubbardError> {
    let wfc = pp
        .atomic_wavefunctions()
        .and_then(|w| w.get(channel))
        .ok_or_else(|| invalid(format!("PP_CHI channel {channel} missing")))?;
    let sq: Vec<f64> = wfc.radial_times_r.iter().map(|&v| v * v).collect();
    pp.mesh().integrate(&sq).map_err(numerical)
}
/// Check a Hubbard channel: present, `l <= 3`, unit radial norm within
/// [`CHI_NORM_TOLERANCE`]. Capability error otherwise.
pub fn validate_hubbard_channel(
    pp: &Pseudopotential,
    channel: usize,
    what: &str,
) -> Result<(), HubbardError> {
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
    let norm = radial_norm_squared(pp, channel)?;
    if !norm.is_finite() || (norm - 1.).abs() > CHI_NORM_TOLERANCE {
        return Err(HubbardError::Capability(format!(
            "{what}: int chi^2 dr = {norm:.9} differs from 1 by more than {CHI_NORM_TOLERANCE:e}"
        )));
    }
    Ok(())
}
/// The radial function scaled to unit norm, with the same arithmetic as the
/// R4A builder (one reciprocal square root, one product per sample).
pub(crate) fn normalized_radial(
    pp: &Pseudopotential,
    channel: usize,
) -> Result<Vec<f64>, HubbardError> {
    let wfc = &pp
        .atomic_wavefunctions()
        .ok_or_else(|| invalid("missing PSWFC"))?[channel];
    let norm_sq = radial_norm_squared(pp, channel)?;
    if !norm_sq.is_finite() || norm_sq <= 1e-16 {
        return Err(numerical(format!(
            "atomic wavefunction channel {channel} has zero or non-finite radial norm"
        )));
    }
    let inv = 1.0 / norm_sq.sqrt();
    Ok(wfc.radial_times_r.iter().map(|&v| v * inv).collect())
}

/// AO matrix `Phi(k)` (`N_pw x sum (2l+1)`), columns in channel order then
/// `m = -l..l`. Rows follow `basis.momenta()` (`k + G`, Cartesian).
pub fn atomic_orbital_columns(
    basis: &PlaneWaveBasis,
    volume_bohr3: f64,
    channels: &[AoChannel<'_>],
    rule: RadialEvenRule,
) -> Result<ComplexMatrix, HubbardError> {
    if !volume_bohr3.is_finite() || volume_bohr3 <= 0. {
        return Err(invalid("volume"));
    }
    if channels.iter().any(|c| c.l > MAX_L) {
        return Err(HubbardError::Capability("AO channel with l > 3".into()));
    }
    let n_pw = basis.momenta().len();
    let n_ao: usize = channels.iter().map(|c| 2 * c.l + 1).sum();
    let inv_sqrt_vol = 1.0 / volume_bohr3.sqrt();
    // One normalized radial function per distinct (dataset, channel).
    let mut radials: Vec<Vec<f64>> = Vec::with_capacity(channels.len());
    let mut radial_of = Vec::with_capacity(channels.len());
    let mut seen: Vec<(*const Pseudopotential, usize)> = Vec::new();
    for c in channels {
        let key = (c.potential as *const Pseudopotential, c.channel);
        if let Some(i) = seen.iter().position(|k| *k == key) {
            radial_of.push(i);
        } else {
            seen.push(key);
            radials.push(normalized_radial(c.potential, c.channel)?);
            radial_of.push(radials.len() - 1);
        }
    }
    let mut cache: BTreeMap<(usize, u64), f64> = BTreeMap::new();
    let mut out = ComplexMatrix::zeros(n_pw, n_ao).map_err(numerical)?;
    let mut col = 0;
    for (c, &ri) in channels.iter().zip(&radial_of) {
        let pos = c.position_cartesian_bohr;
        let il = C::new(0.0, -1.0).powu(c.l as u32);
        for m in -(c.l as isize)..=(c.l as isize) {
            for (ig, g) in basis.momenta().iter().enumerate() {
                let angle =
                    g.cartesian[0] * pos[0] + g.cartesian[1] * pos[1] + g.cartesian[2] * pos[2];
                let phase = C::from_polar(1.0, -angle);
                let q2_bits = g.norm_squared.to_bits();
                let r_val = if let Some(&v) = cache.get(&(ri, q2_bits)) {
                    v
                } else {
                    let v = projector_transform_with_rule(
                        c.potential.mesh(),
                        c.l,
                        &radials[ri],
                        g.norm_squared.sqrt(),
                        rule,
                    )
                    .map_err(numerical)?
                        * inv_sqrt_vol;
                    cache.insert((ri, q2_bits), v);
                    v
                };
                let y = if g.norm_squared == 0.0 {
                    if c.l == 0 {
                        1.0 / (4.0 * PI).sqrt()
                    } else {
                        0.0
                    }
                } else {
                    real_spherical_harmonic(c.l, m, g.cartesian).map_err(numerical)?
                };
                // Same operation order as the R4A builder with coefficient 1.
                let mut sum = C::default();
                sum += il * (1.0 * r_val * y);
                out[(ig, col)] = phase * sum;
            }
            col += 1;
        }
    }
    out.validate_finite().map_err(numerical)?;
    Ok(out)
}

/// Hubbard columns at one k and their projector diagnostics.
#[derive(Clone, Debug)]
pub struct ProjectorColumns {
    /// `N_pw x N_hub` (rows as the AO matrix).
    pub columns: ComplexMatrix,
    /// Smallest eigenvalue of `O = Phi^H Phi` (ortho-atomic; `NaN` for atomic).
    pub min_overlap_eigenvalue: f64,
    /// `max |Phi_H^H Phi_H - I|` on the Hubbard subset (gate for ortho-atomic;
    /// for atomic the reported non-orthogonality incl. plane-wave truncation).
    pub orthonormality_defect: f64,
}
/// Select (atomic) or Loewdin-orthonormalize then select (ortho-atomic) the
/// Hubbard columns `hubbard` (indices into the AO matrix) at k index `k`.
pub fn hubbard_columns(
    ao: &ComplexMatrix,
    hubbard: &[usize],
    kind: ProjectorKind,
    k: usize,
) -> Result<ProjectorColumns, HubbardError> {
    let n_ao = ao.cols();
    if hubbard.iter().any(|&c| c >= n_ao) {
        return Err(invalid("Hubbard column outside the AO set"));
    }
    let rows = ao.rows();
    let mut columns = ComplexMatrix::zeros(rows, hubbard.len()).map_err(numerical)?;
    let mut min_overlap_eigenvalue = f64::NAN;
    match kind {
        ProjectorKind::Atomic => {
            for (j, &c) in hubbard.iter().enumerate() {
                columns.column_mut(j).copy_from_slice(ao.column(c));
            }
        }
        ProjectorKind::OrthoAtomic => {
            let mut o = gemm(ao, MatrixOp::Adjoint, ao, MatrixOp::Identity).map_err(numerical)?;
            for j in 0..n_ao {
                o[(j, j)] = C::new(o[(j, j)].re, 0.);
                for i in 0..j {
                    let average = (o[(i, j)] + o[(j, i)].conj()) * 0.5;
                    o[(i, j)] = average;
                    o[(j, i)] = average.conj();
                }
            }
            let (lambda, w) = hermitian_eigh(&o).map_err(numerical)?;
            let min = lambda.first().copied().unwrap_or(f64::INFINITY);
            min_overlap_eigenvalue = min;
            if min.is_nan() || min <= SINGULAR_TOLERANCE {
                return Err(HubbardError::Singular {
                    k,
                    min_eigenvalue: min,
                });
            }
            // X[:, H] = W diag(lambda^-1/2) W^H[:, H], then Phi~_H = Phi X[:, H].
            let mut scaled = ComplexMatrix::zeros(n_ao, hubbard.len()).map_err(numerical)?;
            for (j, &c) in hubbard.iter().enumerate() {
                for a in 0..n_ao {
                    scaled[(a, j)] = w[(c, a)].conj() / lambda[a].sqrt();
                }
            }
            let x = gemm(&w, MatrixOp::Identity, &scaled, MatrixOp::Identity).map_err(numerical)?;
            columns = gemm(ao, MatrixOp::Identity, &x, MatrixOp::Identity).map_err(numerical)?;
        }
    }
    let overlap =
        gemm(&columns, MatrixOp::Adjoint, &columns, MatrixOp::Identity).map_err(numerical)?;
    let mut defect = 0_f64;
    for j in 0..hubbard.len() {
        for i in 0..hubbard.len() {
            let target = if i == j { 1. } else { 0. };
            defect = defect.max((overlap[(i, j)] - target).norm());
        }
    }
    Ok(ProjectorColumns {
        columns,
        min_overlap_eigenvalue,
        orthonormality_defect: defect,
    })
}
