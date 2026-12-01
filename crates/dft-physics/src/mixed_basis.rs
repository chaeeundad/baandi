//! Joint variational plane-wave + PW-orthogonalized atomic-orbital (PW + AO)
//! mixed-basis operator, orthonormal eigensolver, and exact analytic Pulay force
//! evaluator (ADR 0065).
//!
//! All quantities use Hartree atomic units ($\hbar = m_e = e = 1$: Bohr, Hartree,
//! cell volume $\Omega$).

use crate::hamiltonian::{Hamiltonian, HamiltonianError};
use dft_basis::PlaneWaveBasis;
use dft_geometry::{Atom, Cell};
use dft_numerics::linalg::{ComplexMatrix, LinalgError, MatrixOp, gemm, hermitian_eigh};
use dft_solvers::{LinearOperator, SolverError};
use dft_upf::Pseudopotential;
use dft_upf::radial::{RadialError, projector_transform, real_spherical_harmonics_upto};
use ndarray::Array3;
use num_complex::Complex64;
use std::collections::HashMap;
use std::f64::consts::PI;
use thiserror::Error;

/// Null-mode threshold below which dropped Gram eigenvalues correspond to
/// numerically zero complement vectors and contribute zero to Pulay forces.
pub const NULL_OVERLAP_FLOOR: f64 = 1e-24;

/// Minimum relative spectral gap `(lam_min_kept - lam_max_dropped) / lam_min_kept`
/// required for numerically stable Daleckii–Krein projector-derivative forces.
pub const DALECKII_KREIN_MIN_GAP_RATIO: f64 = 1e-6;

/// Analytic Gaussian shell specification: $R_{l,\alpha}(r) = N_{l,\alpha} r^l e^{-\alpha r^2}$
/// normalized to $\int_0^\infty r^2 |R_{l,\alpha}(r)|^2\,dr = 1$.
#[derive(Clone, Debug, PartialEq)]
pub struct GaussianShellSpec {
    pub species: String,
    pub l: usize,
    pub alpha_bohr_inv2: f64,
}

/// Atomic-orbital complement enrichment mode (ADR 0065).
#[derive(Clone, Debug, Default, PartialEq)]
pub enum AoEnrichmentMode {
    /// Normalized UPF `PP_PSWFC` channels ($l \le 3$).
    #[default]
    Pswfc,
    /// Normalized UPF `PP_PSWFC` channels plus exact $L^2$-orthogonal
    /// radial-breathing dilation channels ($l \le 2$, avoiding mesh differentiation).
    PswfcRadialDeriv,
    /// Analytic contracted-Gaussian shells with closed-form Fourier–Bessel transforms.
    ContractedGaussian(Vec<GaussianShellSpec>),
}

impl AoEnrichmentMode {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Pswfc => "pswfc",
            Self::PswfcRadialDeriv => "pswfc_radial_deriv",
            Self::ContractedGaussian(_) => "contracted_gaussian",
        }
    }
}

/// Policy governing analytic Pulay forces when non-null complement modes
/// ($\lambda_b > 10^{-24}$) are truncated by `overlap_threshold`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TruncationForcePolicy {
    /// Reject force evaluation whenever any non-null complement mode is truncated.
    #[default]
    FailClosed,
    /// Include the exact Kato / Daleckii–Krein projector-derivative correction
    /// $\Delta F^{\mathrm{Pulay,trunc}}$, failing closed only when the kept/dropped
    /// spectral gap ratio is $\le 10^{-6}$.
    ExactDaleckiiKrein,
}

impl TruncationForcePolicy {
    pub fn label(self) -> &'static str {
        match self {
            Self::FailClosed => "fail_closed",
            Self::ExactDaleckiiKrein => "exact_daleckii_krein",
        }
    }
}

/// Configuration for the Track A PW + AO mixed-basis solver (ADR 0065).
#[derive(Clone, Debug, PartialEq)]
pub struct MixedBasisConfig {
    /// Augmentation sphere kinetic-energy cutoff in Hartree (`ecut_aug_ha > ecut_pw_ha`).
    pub ecut_aug_ha: f64,
    /// Atomic-orbital enrichment basis on the complement shell.
    pub enrichment: AoEnrichmentMode,
    /// Eigenvalue threshold $\tau_{\mathrm{svd}}$ for canonical orthonormalization of
    /// the AO complement Gram matrix $\tilde{S} = \tilde{\Phi}^\dagger \tilde{\Phi}$.
    pub overlap_threshold: f64,
    /// Analytic Pulay force policy when non-null complement modes are truncated.
    pub truncation_force_policy: TruncationForcePolicy,
    /// Maximum mixed-basis dimension for exact dense `hermitian_eigh` assembly;
    /// larger dimensions use the orthonormal block Davidson eigensolver.
    pub dense_solver_max_dim: usize,
    /// Optional species allow-list; `None` enriches all species.
    pub species_filter: Option<Vec<String>>,
}

impl MixedBasisConfig {
    pub fn new(ecut_aug_ha: f64) -> Self {
        Self {
            ecut_aug_ha,
            enrichment: AoEnrichmentMode::Pswfc,
            overlap_threshold: 1e-10,
            truncation_force_policy: TruncationForcePolicy::FailClosed,
            dense_solver_max_dim: 768,
            species_filter: None,
        }
    }

    pub fn validate(&self, ecut_pw_ha: f64) -> Result<(), MixedBasisError> {
        if !ecut_pw_ha.is_finite() || ecut_pw_ha <= 0.0 {
            return Err(MixedBasisError::InvalidConfig(
                "ecut_pw_ha must be finite and positive".into(),
            ));
        }
        if !self.ecut_aug_ha.is_finite() || self.ecut_aug_ha <= ecut_pw_ha {
            return Err(MixedBasisError::InvalidConfig(format!(
                "ecut_aug_ha ({}) must be finite and strictly greater than ecut_pw_ha ({})",
                self.ecut_aug_ha, ecut_pw_ha
            )));
        }
        if !self.overlap_threshold.is_finite()
            || self.overlap_threshold <= 0.0
            || self.overlap_threshold >= 1.0
        {
            return Err(MixedBasisError::InvalidConfig(format!(
                "overlap_threshold ({}) must be finite and in (0, 1)",
                self.overlap_threshold
            )));
        }
        if let AoEnrichmentMode::ContractedGaussian(specs) = &self.enrichment {
            for spec in specs {
                if spec.species.is_empty() {
                    return Err(MixedBasisError::InvalidConfig(
                        "gaussian shell species label must not be empty".into(),
                    ));
                }
                if spec.l > 3 {
                    return Err(MixedBasisError::InvalidConfig(format!(
                        "gaussian shell angular momentum l={} exceeds maximum supported l=3",
                        spec.l
                    )));
                }
                if !spec.alpha_bohr_inv2.is_finite() || spec.alpha_bohr_inv2 <= 0.0 {
                    return Err(MixedBasisError::InvalidConfig(format!(
                        "gaussian shell exponent alpha={} must be finite and positive",
                        spec.alpha_bohr_inv2
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Borrowed species potential lookup entry for `MixedBasisSpace`.
#[derive(Clone, Copy)]
pub struct MixedBasisSpecies<'a> {
    pub label: &'a str,
    pub potential: &'a Pseudopotential,
}

/// Per-k-point mixed-basis telemetry.
#[derive(Clone, Debug, PartialEq)]
pub struct MixedBasisKReport {
    pub k_fractional: [f64; 3],
    pub n_pw: usize,
    pub n_aug: usize,
    pub n_ao_raw: usize,
    pub n_ao_kept: usize,
    pub dropped_modes: usize,
    pub min_kept_schur_eig: Option<f64>,
    pub max_dropped_schur_eig: Option<f64>,
}

/// Aggregate mixed-basis telemetry across all k-points.
#[derive(Clone, Debug, PartialEq)]
pub struct MixedBasisReport {
    pub n_pw_per_k: Vec<usize>,
    pub n_aug_per_k: Vec<usize>,
    pub n_ao_raw: usize,
    pub n_ao_kept_per_k: Vec<usize>,
    pub dropped_modes_per_k: Vec<usize>,
    pub min_kept_schur_eig: Option<f64>,
    pub max_dropped_schur_eig: Option<f64>,
    pub ecut_pw_ha: f64,
    pub ecut_aug_ha: f64,
    pub enrichment_label: &'static str,
}

impl MixedBasisReport {
    pub fn from_k_reports(
        reports: &[MixedBasisKReport],
        ecut_pw_ha: f64,
        ecut_aug_ha: f64,
        enrichment_label: &'static str,
    ) -> Self {
        let n_pw_per_k = reports.iter().map(|r| r.n_pw).collect();
        let n_aug_per_k = reports.iter().map(|r| r.n_aug).collect();
        let n_ao_raw = reports.first().map_or(0, |r| r.n_ao_raw);
        let n_ao_kept_per_k = reports.iter().map(|r| r.n_ao_kept).collect();
        let dropped_modes_per_k = reports.iter().map(|r| r.dropped_modes).collect();
        let min_kept_schur_eig = reports
            .iter()
            .filter_map(|r| r.min_kept_schur_eig)
            .reduce(f64::min);
        let max_dropped_schur_eig = reports
            .iter()
            .filter_map(|r| r.max_dropped_schur_eig)
            .reduce(f64::max);
        Self {
            n_pw_per_k,
            n_aug_per_k,
            n_ao_raw,
            n_ao_kept_per_k,
            dropped_modes_per_k,
            min_kept_schur_eig,
            max_dropped_schur_eig,
            ecut_pw_ha,
            ecut_aug_ha,
            enrichment_label,
        }
    }
}

/// Structured, fail-closed errors for mixed-basis construction, solving, and forces.
#[derive(Debug, Error)]
pub enum MixedBasisError {
    #[error("mixed_basis configuration error: {0}")]
    InvalidConfig(String),
    #[error("mixed_basis nested sphere invariant violated: {0}")]
    BasisNotNested(String),
    #[error("mixed_basis unknown species '{0}'")]
    UnknownSpecies(String),
    #[error("mixed_basis dimension mismatch: {0}")]
    Shape(String),
    #[error("mixed_basis non-finite numerical value encountered: {0}")]
    NonFinite(String),
    #[error("mixed_basis Hermitian defect {defect:e} exceeds tolerance {allowed:e}")]
    NotHermitian { defect: f64, allowed: f64 },
    #[error(
        "mixed_basis forces rejected under fail_closed policy: {dropped_modes} complement mode(s) truncated (max dropped eigenvalue {max_dropped_eig:e} > {NULL_OVERLAP_FLOOR:e}); lower overlap_threshold or opt into truncation_force_policy = exact_daleckii_krein"
    )]
    TruncatedBasisForcesRejected {
        dropped_modes: usize,
        max_dropped_eig: f64,
    },
    #[error(
        "mixed_basis Daleckii-Krein forces rejected: boundary gap ratio {gap_ratio:e} <= {DALECKII_KREIN_MIN_GAP_RATIO:e} (min_kept={min_kept_eig:e}, max_dropped={max_dropped_eig:e})"
    )]
    TruncatedBasisGapTooSmall {
        min_kept_eig: f64,
        max_dropped_eig: f64,
        gap_ratio: f64,
    },
    #[error(
        "mixed_basis block Davidson did not converge in {iterations} iterations (max residual {max_residual:e} > tol {tolerance:e})"
    )]
    DavidsonDidNotConverge {
        iterations: usize,
        max_residual: f64,
        tolerance: f64,
    },
    #[error(transparent)]
    Linalg(#[from] LinalgError),
    #[error(transparent)]
    Radial(#[from] RadialError),
    #[error(transparent)]
    Hamiltonian(#[from] HamiltonianError),
    #[error(transparent)]
    Solver(#[from] SolverError),
}

/// Analytic $L^2(\mathbb{R}^3)$ radial normalization constant $N_{l,\alpha}$ such that
/// $R_{l,\alpha}(r) = N_{l,\alpha} r^l e^{-\alpha r^2}$ satisfies
/// $\int_0^\infty r^2 |R_{l,\alpha}(r)|^2\,dr = 1$.
pub fn gaussian_radial_norm(l: usize, alpha_bohr_inv2: f64) -> Result<f64, MixedBasisError> {
    if l > 3 || !alpha_bohr_inv2.is_finite() || alpha_bohr_inv2 <= 0.0 {
        return Err(MixedBasisError::InvalidConfig(format!(
            "gaussian_radial_norm requires l <= 3 and finite alpha > 0, got l={l}, alpha={alpha_bohr_inv2}"
        )));
    }
    // (2l + 1)!! for l = 0..=3: 1, 3, 15, 105
    let double_fact: f64 = match l {
        0 => 1.0,
        1 => 3.0,
        2 => 15.0,
        3 => 105.0,
        _ => unreachable!(),
    };
    let pow2 = (1usize << (l + 2)) as f64; // 2^(l+2)
    let two_alpha_pow = (2.0 * alpha_bohr_inv2).powf(l as f64 + 1.5);
    let norm = (pow2 * two_alpha_pow / (double_fact * PI.sqrt())).sqrt();
    if !norm.is_finite() {
        return Err(MixedBasisError::NonFinite(
            "gaussian_radial_norm overflow".into(),
        ));
    }
    Ok(norm)
}

/// Exact closed-form radial Fourier–Bessel transform of the normalized Gaussian shell
/// $R_{l,\alpha}(r) = N_{l,\alpha} r^l e^{-\alpha r^2}$:
/// $$f_{l,\alpha}(q) = 4\pi \int_0^\infty r^2 R_{l,\alpha}(r)\, j_l(qr)\,dr
///   = 4\pi N_{l,\alpha} \frac{\sqrt{\pi}}{4 \alpha^{l+3/2}} \left(\frac{q}{2}\right)^l e^{-q^2/(4\alpha)}.$$
pub fn gaussian_radial_transform(
    l: usize,
    alpha_bohr_inv2: f64,
    q: f64,
) -> Result<f64, MixedBasisError> {
    if !q.is_finite() || q < 0.0 {
        return Err(MixedBasisError::NonFinite(
            "gaussian_radial_transform requires finite q >= 0".into(),
        ));
    }
    let norm = gaussian_radial_norm(l, alpha_bohr_inv2)?;
    let prefactor = PI * PI.sqrt() * norm / alpha_bohr_inv2.powf(l as f64 + 1.5);
    let q_pow = if l == 0 {
        1.0
    } else {
        (0.5 * q).powi(l as i32)
    };
    let val = prefactor * q_pow * (-(q * q) / (4.0 * alpha_bohr_inv2)).exp();
    if !val.is_finite() {
        return Err(MixedBasisError::NonFinite(
            "gaussian_radial_transform produced non-finite value".into(),
        ));
    }
    Ok(val)
}

/// Orthonormalized PW + AO complement subspace at a single Bloch wavevector $\mathbf{k}$.
///
/// The isometric embedding $Q(\mathbf{k}) = [\iota_{\mathrm{PW}},\, \iota_{\mathrm{comp}}\chi(\mathbf{k})]$
/// maps mixed-basis vectors $u \in \mathbb{C}^{N_{\mathrm{PW}} + N_{\mathrm{AO}}^{\mathrm{eff}}}$
/// into the augmentation sphere $\mathcal{G}_{\mathrm{aug}}(\mathbf{k})$ with
/// $Q^\dagger Q = I_{N_{\mathrm{mixed}}}$ identically.
#[derive(Clone, Debug)]
pub struct MixedBasisSpace {
    k_fractional: [f64; 3],
    n_pw: usize,
    n_aug: usize,
    n_ao_raw: usize,
    n_ao_kept: usize,
    n_atoms: usize,
    pw_to_aug: Vec<usize>,
    comp_to_aug: Vec<usize>,
    comp_momenta: Vec<[f64; 3]>,
    pw_kinetic_diag: Vec<f64>,
    /// Raw PW-orthogonalized AO complement matrix $\tilde{\Phi}$ (`n_comp × n_ao_raw`).
    phi_comp: ComplexMatrix,
    /// Input atom index $I \in 0..N_{\mathrm{atoms}}$ owning each raw AO column $\mu$.
    ao_atom_index: Vec<usize>,
    /// Orthonormalization + kinetic-canonical transform $X = V_+ \Lambda_+^{-1/2} W_\chi$ (`n_ao_raw × n_ao_kept`).
    x_orth: ComplexMatrix,
    /// Orthonormal AO complement columns $\chi = \tilde{\Phi} X$ (`n_comp × n_ao_kept`).
    chi: ComplexMatrix,
    /// Exact diagonal kinetic energies of the kinetic-canonical complement columns $\chi$.
    chi_kinetic_diag: Vec<f64>,
    /// Kinetic-canonical unitary rotation $W_\chi$ (`n_ao_kept × n_ao_kept`), so $d_{\mathrm{can}} = W_\chi d$.
    w_chi: ComplexMatrix,
    /// Full eigensystem of $\tilde{S} = \tilde{\Phi}^\dagger \tilde{\Phi}$ for exact Daleckii–Krein forces.
    v_all: ComplexMatrix,
    eigs_all: Vec<f64>,
    kept_indices: Vec<usize>,
    dropped_indices: Vec<usize>,
}

enum RadialChannel<'a> {
    Pswfc {
        mesh: &'a dft_upf::radial::RadialMesh,
        l: usize,
        chi_hat: Vec<f64>,
    },
    PswfcDeriv {
        mesh: &'a dft_upf::radial::RadialMesh,
        l: usize,
        chi_hat: Vec<f64>,
        r_times_chi_hat: Vec<f64>,
    },
    Gaussian {
        l: usize,
        alpha: f64,
    },
}

impl RadialChannel<'_> {
    fn l(&self) -> usize {
        match self {
            Self::Pswfc { l, .. } | Self::PswfcDeriv { l, .. } | Self::Gaussian { l, .. } => *l,
        }
    }

    fn eval(&self, q: f64) -> Result<f64, MixedBasisError> {
        match self {
            Self::Pswfc { mesh, l, chi_hat } => Ok(projector_transform(mesh, *l, chi_hat, q)?),
            Self::PswfcDeriv {
                mesh,
                l,
                chi_hat,
                r_times_chi_hat,
            } => {
                let f_val = projector_transform(mesh, *l, chi_hat, q)?;
                let j_next = projector_transform(mesh, *l + 1, r_times_chi_hat, q)?;
                let scale = (*l as f64 + 1.5).sqrt();
                let val = (-(*l as f64 + 1.5) * f_val + q * j_next) / scale;
                if !val.is_finite() {
                    return Err(MixedBasisError::NonFinite(
                        "pswfc_radial_deriv transform produced non-finite value".into(),
                    ));
                }
                Ok(val)
            }
            Self::Gaussian { l, alpha } => gaussian_radial_transform(*l, *alpha, q),
        }
    }
}

fn symmetrize_hermitian(mat: &mut ComplexMatrix) -> Result<(), MixedBasisError> {
    let n = mat.rows();
    if n != mat.cols() {
        return Err(MixedBasisError::Shape(
            "symmetrize_hermitian requires square matrix".into(),
        ));
    }
    let scale = mat
        .as_slice()
        .iter()
        .map(|z| z.norm())
        .fold(1.0_f64, f64::max);
    let mut max_defect = 0.0_f64;
    for j in 0..n {
        let d_im = mat[(j, j)].im.abs();
        max_defect = max_defect.max(d_im);
        mat[(j, j)] = Complex64::new(mat[(j, j)].re, 0.0);
        for i in 0..j {
            let a = mat[(i, j)];
            let b = mat[(j, i)];
            max_defect = max_defect.max((a - b.conj()).norm());
            let avg = 0.5 * (a + b.conj());
            mat[(i, j)] = avg;
            mat[(j, i)] = avg.conj();
        }
    }
    let allowed = 1e-10 * scale;
    if !max_defect.is_finite() {
        return Err(MixedBasisError::NonFinite(
            "non-finite matrix entry during Hermitian symmetrization".into(),
        ));
    }
    if max_defect > allowed {
        return Err(MixedBasisError::NotHermitian {
            defect: max_defect,
            allowed,
        });
    }
    Ok(())
}

impl MixedBasisSpace {
    /// Construct the orthonormal PW + AO complement subspace at the Bloch wavevector
    /// shared by `basis_pw` and `basis_aug`.
    pub fn new(
        cell: &Cell,
        basis_pw: &PlaneWaveBasis,
        basis_aug: &PlaneWaveBasis,
        atoms: &[Atom],
        species: &[MixedBasisSpecies<'_>],
        config: &MixedBasisConfig,
    ) -> Result<Self, MixedBasisError> {
        config.validate(basis_pw.cutoff().0)?;

        // Check shared Bloch wavevector.
        for axis in 0..3 {
            if (basis_pw.k_fractional()[axis] - basis_aug.k_fractional()[axis]).abs() > 1e-13 {
                return Err(MixedBasisError::BasisNotNested(format!(
                    "basis_pw k={:?} differs from basis_aug k={:?}",
                    basis_pw.k_fractional(),
                    basis_aug.k_fractional()
                )));
            }
        }

        // Exact injective partitioning G_aug = G_PW ⊔ G_comp.
        let n_pw = basis_pw.vectors().len();
        let n_aug = basis_aug.vectors().len();
        let mut aug_lookup: HashMap<[i32; 3], usize> = HashMap::with_capacity(n_aug);
        for (idx_aug, g) in basis_aug.vectors().iter().enumerate() {
            aug_lookup.insert(g.miller, idx_aug);
        }
        let mut in_pw = vec![false; n_aug];
        let mut pw_to_aug = Vec::with_capacity(n_pw);
        for g_pw in basis_pw.vectors() {
            let Some(&idx_aug) = aug_lookup.get(&g_pw.miller) else {
                return Err(MixedBasisError::BasisNotNested(format!(
                    "PW Miller index {:?} not found in augmentation sphere",
                    g_pw.miller
                )));
            };
            if in_pw[idx_aug] {
                return Err(MixedBasisError::BasisNotNested(format!(
                    "duplicate PW Miller index {:?}",
                    g_pw.miller
                )));
            }
            in_pw[idx_aug] = true;
            pw_to_aug.push(idx_aug);
        }
        let mut comp_to_aug = Vec::with_capacity(n_aug.saturating_sub(n_pw));
        for (idx_aug, &is_pw) in in_pw.iter().enumerate() {
            if !is_pw {
                comp_to_aug.push(idx_aug);
            }
        }
        if pw_to_aug.len() + comp_to_aug.len() != n_aug {
            return Err(MixedBasisError::BasisNotNested(format!(
                "partition mismatch: {} + {} != {}",
                pw_to_aug.len(),
                comp_to_aug.len(),
                n_aug
            )));
        }

        let aug_momenta = basis_aug.momenta();
        let pw_kinetic_diag: Vec<f64> = pw_to_aug
            .iter()
            .map(|&idx| 0.5 * aug_momenta[idx].norm_squared)
            .collect();
        let n_comp = comp_to_aug.len();
        let comp_momenta: Vec<[f64; 3]> = comp_to_aug
            .iter()
            .map(|&idx| aug_momenta[idx].cartesian)
            .collect();
        let comp_q2: Vec<f64> = comp_to_aug
            .iter()
            .map(|&idx| aug_momenta[idx].norm_squared)
            .collect();
        let comp_kinetic_diag: Vec<f64> = comp_q2.iter().map(|&q2| 0.5 * q2).collect();

        // Build per-species radial channels once.
        let mut species_channels: HashMap<&str, Vec<RadialChannel<'_>>> = HashMap::new();
        for sp in species {
            let allowed = config
                .species_filter
                .as_ref()
                .is_none_or(|list| list.iter().any(|s| s == sp.label));
            let mut chans = Vec::new();
            if allowed {
                match &config.enrichment {
                    AoEnrichmentMode::Pswfc | AoEnrichmentMode::PswfcRadialDeriv => {
                        let add_deriv =
                            matches!(config.enrichment, AoEnrichmentMode::PswfcRadialDeriv);
                        let mesh = sp.potential.mesh();
                        for wfc in sp.potential.atomic_wavefunctions().unwrap_or(&[]) {
                            if wfc.l > 3 {
                                continue;
                            }
                            let sq: Vec<f64> = wfc.radial_times_r.iter().map(|&v| v * v).collect();
                            let norm_sq = mesh.integrate(&sq)?;
                            if !norm_sq.is_finite() || norm_sq <= 1e-30 {
                                continue;
                            }
                            let inv_norm = 1.0 / norm_sq.sqrt();
                            let chi_hat: Vec<f64> =
                                wfc.radial_times_r.iter().map(|&v| v * inv_norm).collect();
                            if add_deriv && wfc.l <= 2 {
                                let r_times_chi_hat: Vec<f64> = mesh
                                    .r()
                                    .iter()
                                    .zip(&chi_hat)
                                    .map(|(&r, &c)| r * c)
                                    .collect();
                                chans.push(RadialChannel::Pswfc {
                                    mesh,
                                    l: wfc.l,
                                    chi_hat: chi_hat.clone(),
                                });
                                chans.push(RadialChannel::PswfcDeriv {
                                    mesh,
                                    l: wfc.l,
                                    chi_hat,
                                    r_times_chi_hat,
                                });
                            } else {
                                chans.push(RadialChannel::Pswfc {
                                    mesh,
                                    l: wfc.l,
                                    chi_hat,
                                });
                            }
                        }
                    }
                    AoEnrichmentMode::ContractedGaussian(specs) => {
                        for spec in specs {
                            if spec.species == sp.label {
                                chans.push(RadialChannel::Gaussian {
                                    l: spec.l,
                                    alpha: spec.alpha_bohr_inv2,
                                });
                            }
                        }
                    }
                }
            }
            species_channels.insert(sp.label, chans);
        }

        // Validate every atom's species exists and count total raw AO columns.
        let mut max_l: Option<usize> = None;
        let mut n_ao_raw = 0usize;
        for atom in atoms {
            let Some(chans) = species_channels.get(atom.species.as_str()) else {
                return Err(MixedBasisError::UnknownSpecies(atom.species.clone()));
            };
            for ch in chans {
                let l = ch.l();
                max_l = Some(max_l.map_or(l, |cur| cur.max(l)));
                n_ao_raw += 2 * l + 1;
            }
        }

        // Precompute real spherical harmonics on complement shell once.
        let volume = cell.volume_bohr3();
        if !volume.is_finite() || volume <= 0.0 {
            return Err(MixedBasisError::InvalidConfig(
                "cell volume must be finite and positive".into(),
            ));
        }
        let inv_sqrt_vol = 1.0 / volume.sqrt();
        let stride = max_l.map_or(0, |l| (l + 1) * (l + 1));
        let mut harmonics = vec![0.0_f64; stride * n_comp];
        if let Some(lmax) = max_l {
            for ic in 0..n_comp {
                if comp_q2[ic] > 0.0 {
                    real_spherical_harmonics_upto(
                        lmax,
                        comp_momenta[ic],
                        &mut harmonics[ic * stride..(ic + 1) * stride],
                    )?;
                } else {
                    harmonics[ic * stride] = 1.0 / (4.0 * PI).sqrt();
                }
            }
        }

        // Precompute atom-independent radial * Y_lm vectors per species & channel.
        let mut species_radial_y: HashMap<&str, Vec<(usize, Vec<f64>)>> = HashMap::new();
        for (&label, chans) in &species_channels {
            let mut per_chan = Vec::with_capacity(chans.len());
            for ch in chans {
                let l = ch.l();
                let ms = 2 * l + 1;
                let mut cache: HashMap<u64, f64> = HashMap::new();
                let mut ry = vec![0.0_f64; ms * n_comp];
                for ic in 0..n_comp {
                    let q2_bits = comp_q2[ic].to_bits();
                    let radial = match cache.get(&q2_bits) {
                        Some(&v) => v,
                        None => {
                            let v = ch.eval(comp_q2[ic].sqrt())? * inv_sqrt_vol;
                            cache.insert(q2_bits, v);
                            v
                        }
                    };
                    for (mi, m) in (-(l as isize)..=l as isize).enumerate() {
                        let y = if comp_q2[ic] == 0.0 {
                            if l == 0 { 1.0 / (4.0 * PI).sqrt() } else { 0.0 }
                        } else {
                            harmonics[ic * stride + (l * l + l).wrapping_add_signed(m)]
                        };
                        ry[mi * n_comp + ic] = radial * y;
                    }
                }
                per_chan.push((l, ry));
            }
            species_radial_y.insert(label, per_chan);
        }

        // Assemble phi_comp (n_comp × n_ao_raw) in input-atom order.
        let mut phi_comp = ComplexMatrix::zeros(n_comp, n_ao_raw)?;
        let mut ao_atom_index = Vec::with_capacity(n_ao_raw);
        let mut col_idx = 0usize;
        let mut phases = vec![Complex64::default(); n_comp];
        for (atom_idx, atom) in atoms.iter().enumerate() {
            if atom.fractional_position.iter().any(|x| !x.is_finite()) {
                return Err(MixedBasisError::NonFinite(format!(
                    "atom {atom_idx} has non-finite fractional position"
                )));
            }
            let wrapped = atom.fractional_position.map(|x| x.rem_euclid(1.0));
            let pos = cell.fractional_to_cartesian_bohr(wrapped);
            let chans = &species_radial_y[atom.species.as_str()];
            if chans.is_empty() {
                continue;
            }
            for (ph, q_vec) in phases.iter_mut().zip(&comp_momenta) {
                let angle = q_vec[0] * pos[0] + q_vec[1] * pos[1] + q_vec[2] * pos[2];
                *ph = Complex64::from_polar(1.0, -angle);
            }
            for (l, ry) in chans {
                let prefactor = Complex64::new(0.0, -1.0).powu(*l as u32);
                let ms = 2 * l + 1;
                for mi in 0..ms {
                    let ry_slice = &ry[mi * n_comp..(mi + 1) * n_comp];
                    let col = phi_comp.column_mut(col_idx);
                    for ic in 0..n_comp {
                        col[ic] = prefactor * phases[ic] * ry_slice[ic];
                    }
                    ao_atom_index.push(atom_idx);
                    col_idx += 1;
                }
            }
        }
        debug_assert_eq!(col_idx, n_ao_raw);

        // Zero-AO or empty-complement short-circuit.
        if n_ao_raw == 0 || n_comp == 0 {
            let eigs_all = vec![0.0; n_ao_raw];
            let mut v_all = ComplexMatrix::zeros(n_ao_raw, n_ao_raw)?;
            for i in 0..n_ao_raw {
                v_all[(i, i)] = Complex64::new(1.0, 0.0);
            }
            let dropped_indices: Vec<usize> = (0..n_ao_raw).collect();
            return Ok(Self {
                k_fractional: basis_pw.k_fractional(),
                n_pw,
                n_aug,
                n_ao_raw,
                n_ao_kept: 0,
                n_atoms: atoms.len(),
                pw_to_aug,
                comp_to_aug,
                comp_momenta,
                pw_kinetic_diag,
                phi_comp,
                ao_atom_index,
                x_orth: ComplexMatrix::zeros(n_ao_raw, 0)?,
                chi: ComplexMatrix::zeros(n_comp, 0)?,
                chi_kinetic_diag: Vec::new(),
                w_chi: ComplexMatrix::zeros(0, 0)?,
                v_all,
                eigs_all,
                kept_indices: Vec::new(),
                dropped_indices,
            });
        }

        // Compute tiny Hermitian Gram matrix S_tilde = phi_comp^† phi_comp (n_ao × n_ao).
        let mut s_tilde = gemm(&phi_comp, MatrixOp::Adjoint, &phi_comp, MatrixOp::Identity)?;
        symmetrize_hermitian(&mut s_tilde)?;
        let (eigs_all, v_all) = hermitian_eigh(&s_tilde)?;

        let mut kept_indices = Vec::new();
        let mut dropped_indices = Vec::new();
        for (idx, &lam) in eigs_all.iter().enumerate() {
            if lam > config.overlap_threshold {
                kept_indices.push(idx);
            } else {
                dropped_indices.push(idx);
            }
        }
        let n_ao_kept = kept_indices.len();

        if n_ao_kept == 0 {
            return Ok(Self {
                k_fractional: basis_pw.k_fractional(),
                n_pw,
                n_aug,
                n_ao_raw,
                n_ao_kept: 0,
                n_atoms: atoms.len(),
                pw_to_aug,
                comp_to_aug,
                comp_momenta,
                pw_kinetic_diag,
                phi_comp,
                ao_atom_index,
                x_orth: ComplexMatrix::zeros(n_ao_raw, 0)?,
                chi: ComplexMatrix::zeros(n_comp, 0)?,
                chi_kinetic_diag: Vec::new(),
                w_chi: ComplexMatrix::zeros(0, 0)?,
                v_all,
                eigs_all,
                kept_indices,
                dropped_indices,
            });
        }

        // Canonical orthonormalization: X_can = V_+ Λ_+^{-1/2}, chi_can = phi_comp * X_can.
        let mut x_can = ComplexMatrix::zeros(n_ao_raw, n_ao_kept)?;
        for (k, &orig_idx) in kept_indices.iter().enumerate() {
            let inv_sqrt = 1.0 / eigs_all[orig_idx].sqrt();
            let src = v_all.column(orig_idx);
            let dst = x_can.column_mut(k);
            for i in 0..n_ao_raw {
                dst[i] = src[i] * inv_sqrt;
            }
        }
        let chi_can = gemm(&phi_comp, MatrixOp::Identity, &x_can, MatrixOp::Identity)?;

        // Rotate into kinetic-canonical gauge: diagonalize T_chi = chi_can^† diag(T_comp) chi_can.
        let mut t_chi_can = ComplexMatrix::zeros(n_comp, n_ao_kept)?;
        for k in 0..n_ao_kept {
            let src = chi_can.column(k);
            let dst = t_chi_can.column_mut(k);
            for ic in 0..n_comp {
                dst[ic] = src[ic] * comp_kinetic_diag[ic];
            }
        }
        let mut t_sub = gemm(&chi_can, MatrixOp::Adjoint, &t_chi_can, MatrixOp::Identity)?;
        symmetrize_hermitian(&mut t_sub)?;
        let (chi_kinetic_diag, w_chi) = hermitian_eigh(&t_sub)?;

        let x_orth = gemm(&x_can, MatrixOp::Identity, &w_chi, MatrixOp::Identity)?;
        let chi = gemm(&chi_can, MatrixOp::Identity, &w_chi, MatrixOp::Identity)?;

        Ok(Self {
            k_fractional: basis_pw.k_fractional(),
            n_pw,
            n_aug,
            n_ao_raw,
            n_ao_kept,
            n_atoms: atoms.len(),
            pw_to_aug,
            comp_to_aug,
            comp_momenta,
            pw_kinetic_diag,
            phi_comp,
            ao_atom_index,
            x_orth,
            chi,
            chi_kinetic_diag,
            w_chi,
            v_all,
            eigs_all,
            kept_indices,
            dropped_indices,
        })
    }

    pub fn k_fractional(&self) -> [f64; 3] {
        self.k_fractional
    }

    pub fn n_pw(&self) -> usize {
        self.n_pw
    }

    pub fn n_aug(&self) -> usize {
        self.n_aug
    }

    pub fn n_comp(&self) -> usize {
        self.comp_to_aug.len()
    }

    pub fn n_ao_raw(&self) -> usize {
        self.n_ao_raw
    }

    pub fn n_ao_kept(&self) -> usize {
        self.n_ao_kept
    }

    pub fn n_mixed(&self) -> usize {
        self.n_pw + self.n_ao_kept
    }

    pub fn n_atoms(&self) -> usize {
        self.n_atoms
    }

    pub fn pw_to_aug(&self) -> &[usize] {
        &self.pw_to_aug
    }

    pub fn comp_to_aug(&self) -> &[usize] {
        &self.comp_to_aug
    }

    pub fn pw_kinetic_diag(&self) -> &[f64] {
        &self.pw_kinetic_diag
    }

    pub fn chi_kinetic_diag(&self) -> &[f64] {
        &self.chi_kinetic_diag
    }

    pub fn phi_comp(&self) -> &ComplexMatrix {
        &self.phi_comp
    }

    pub fn x_orth(&self) -> &ComplexMatrix {
        &self.x_orth
    }

    pub fn chi(&self) -> &ComplexMatrix {
        &self.chi
    }

    pub fn kept_indices(&self) -> &[usize] {
        &self.kept_indices
    }

    pub fn dropped_indices(&self) -> &[usize] {
        &self.dropped_indices
    }

    pub fn eigs_all(&self) -> &[f64] {
        &self.eigs_all
    }

    /// Build per-k telemetry summary.
    pub fn report(&self) -> MixedBasisKReport {
        let min_kept_schur_eig = self
            .kept_indices
            .iter()
            .map(|&i| self.eigs_all[i])
            .reduce(f64::min);
        let max_dropped_schur_eig = self
            .dropped_indices
            .iter()
            .map(|&i| self.eigs_all[i])
            .reduce(f64::max);
        MixedBasisKReport {
            k_fractional: self.k_fractional,
            n_pw: self.n_pw,
            n_aug: self.n_aug,
            n_ao_raw: self.n_ao_raw,
            n_ao_kept: self.n_ao_kept,
            dropped_modes: self.dropped_indices.len(),
            min_kept_schur_eig,
            max_dropped_schur_eig,
        }
    }

    /// Isometric lift $\Psi_{\mathrm{aug}} = Q U_{\mathrm{mixed}}$ (`n_aug × nb`).
    pub fn lift_block(&self, u_mixed: &ComplexMatrix) -> Result<ComplexMatrix, MixedBasisError> {
        if u_mixed.rows() != self.n_mixed() {
            return Err(MixedBasisError::Shape(format!(
                "lift_block expected {} rows, got {}",
                self.n_mixed(),
                u_mixed.rows()
            )));
        }
        let nb = u_mixed.cols();
        let mut psi_aug = ComplexMatrix::zeros(self.n_aug, nb)?;
        for b in 0..nb {
            let u_col = u_mixed.column(b);
            let dst = psi_aug.column_mut(b);
            for (ipw, &iaug) in self.pw_to_aug.iter().enumerate() {
                dst[iaug] = u_col[ipw];
            }
        }
        if self.n_ao_kept > 0 && !self.comp_to_aug.is_empty() && nb > 0 {
            let mut u_ao = ComplexMatrix::zeros(self.n_ao_kept, nb)?;
            for b in 0..nb {
                u_ao.column_mut(b)
                    .copy_from_slice(&u_mixed.column(b)[self.n_pw..]);
            }
            let psi_comp = gemm(&self.chi, MatrixOp::Identity, &u_ao, MatrixOp::Identity)?;
            for b in 0..nb {
                let src = psi_comp.column(b);
                let dst = psi_aug.column_mut(b);
                for (ic, &iaug) in self.comp_to_aug.iter().enumerate() {
                    dst[iaug] = src[ic];
                }
            }
        }
        Ok(psi_aug)
    }

    /// Adjoint projection $U_{\mathrm{mixed}} = Q^\dagger H_{\mathrm{aug}}$ (`n_mixed × nb`).
    pub fn project_block(&self, h_aug: &ComplexMatrix) -> Result<ComplexMatrix, MixedBasisError> {
        if h_aug.rows() != self.n_aug {
            return Err(MixedBasisError::Shape(format!(
                "project_block expected {} rows, got {}",
                self.n_aug,
                h_aug.rows()
            )));
        }
        let nb = h_aug.cols();
        let mut out = ComplexMatrix::zeros(self.n_mixed(), nb)?;
        for b in 0..nb {
            let src = h_aug.column(b);
            let dst = out.column_mut(b);
            for (ipw, &iaug) in self.pw_to_aug.iter().enumerate() {
                dst[ipw] = src[iaug];
            }
        }
        if self.n_ao_kept > 0 && !self.comp_to_aug.is_empty() && nb > 0 {
            let n_comp = self.comp_to_aug.len();
            let mut h_comp = ComplexMatrix::zeros(n_comp, nb)?;
            for b in 0..nb {
                let src = h_aug.column(b);
                let dst = h_comp.column_mut(b);
                for (ic, &iaug) in self.comp_to_aug.iter().enumerate() {
                    dst[ic] = src[iaug];
                }
            }
            let proj_ao = gemm(&self.chi, MatrixOp::Adjoint, &h_comp, MatrixOp::Identity)?;
            for b in 0..nb {
                out.column_mut(b)[self.n_pw..].copy_from_slice(proj_ao.column(b));
            }
        }
        Ok(out)
    }
}

/// Output and exact Hamiltonian-application telemetry from a mixed-basis eigensolve.
#[derive(Clone, Debug)]
pub struct MixedBasisEigenSolve {
    pub eigenvalues: Vec<f64>,
    pub eigenvectors: ComplexMatrix,
    pub residuals: Vec<f64>,
    pub iterations: usize,
    /// Exact count of columns passed to `H_mixed` (`apply_block`) during this solve.
    pub h_columns: usize,
    /// Number of subspace restarts performed during block Davidson (`0` for dense solves).
    pub restarts: usize,
}

/// Orthonormal mixed-basis Hamiltonian $H_{\mathrm{mixed}} = Q^\dagger H_{\mathrm{aug}} Q$,
/// wrapping BAANDI's exact augmentation-sphere `Hamiltonian` with zero operator duplication.
pub struct MixedBasisHamiltonian {
    ham_aug: Hamiltonian,
    space: MixedBasisSpace,
    dense_solver_max_dim: usize,
}

impl MixedBasisHamiltonian {
    pub fn new(
        ham_aug: Hamiltonian,
        space: MixedBasisSpace,
        dense_solver_max_dim: usize,
    ) -> Result<Self, MixedBasisError> {
        if ham_aug.dimension() != space.n_aug() {
            return Err(MixedBasisError::Shape(format!(
                "augmentation Hamiltonian dimension {} != space.n_aug() {}",
                ham_aug.dimension(),
                space.n_aug()
            )));
        }
        Ok(Self {
            ham_aug,
            space,
            dense_solver_max_dim,
        })
    }

    pub fn space(&self) -> &MixedBasisSpace {
        &self.space
    }

    pub fn ham_aug(&self) -> &Hamiltonian {
        &self.ham_aug
    }

    pub fn ham_aug_mut(&mut self) -> &mut Hamiltonian {
        &mut self.ham_aug
    }

    pub fn set_local_potential(&mut self, potential: Array3<f64>) -> Result<(), MixedBasisError> {
        self.ham_aug.set_local_potential(potential)?;
        Ok(())
    }

    pub fn lift_block(&self, u_mixed: &ComplexMatrix) -> Result<ComplexMatrix, MixedBasisError> {
        self.space.lift_block(u_mixed)
    }

    pub fn project_block(&self, h_aug: &ComplexMatrix) -> Result<ComplexMatrix, MixedBasisError> {
        self.space.project_block(h_aug)
    }

    /// Apply $H_{\mathrm{mixed}} = Q^\dagger H_{\mathrm{aug}} Q$ to a block of vectors (`n_mixed × nb`).
    pub fn apply_block(&self, u_mixed: &ComplexMatrix) -> Result<ComplexMatrix, MixedBasisError> {
        let psi_aug = self.space.lift_block(u_mixed)?;
        let mut h_psi_aug = ComplexMatrix::zeros(psi_aug.rows(), psi_aug.cols())?;
        self.ham_aug.apply_block(&psi_aug, &mut h_psi_aug)?;
        self.space.project_block(&h_psi_aug)
    }

    /// Kinetic-canonical diagonal preconditioner:
    /// `[T_pw[g] + v_mean; chi_kinetic_diag[a] + v_mean]`.
    pub fn diagonal_preconditioner(&self) -> Vec<f64> {
        let v = self.ham_aug.local_potential_values();
        let v_mean = if v.is_empty() {
            0.0
        } else {
            v.iter().sum::<f64>() / v.len() as f64
        };
        let mut diag = Vec::with_capacity(self.space.n_mixed());
        diag.extend(self.space.pw_kinetic_diag().iter().map(|&t| t + v_mean));
        diag.extend(self.space.chi_kinetic_diag().iter().map(|&t| t + v_mean));
        diag
    }

    /// Assemble the exact `n_mixed × n_mixed` Hermitian matrix $H_{\mathrm{mixed}}$
    /// column-by-column in batches using `apply_block`.
    pub fn assemble_dense_hamiltonian(&self) -> Result<ComplexMatrix, MixedBasisError> {
        let (h_mat, _) = self.assemble_dense_hamiltonian_counted()?;
        Ok(h_mat)
    }

    fn assemble_dense_hamiltonian_counted(
        &self,
    ) -> Result<(ComplexMatrix, usize), MixedBasisError> {
        let n = self.space.n_mixed();
        let mut h_mat = ComplexMatrix::zeros(n, n)?;
        let mut h_columns = 0usize;
        const BATCH: usize = 32;
        for start in (0..n).step_by(BATCH) {
            let end = (start + BATCH).min(n);
            let width = end - start;
            let mut basis_cols = ComplexMatrix::zeros(n, width)?;
            for (j, col_idx) in (start..end).enumerate() {
                basis_cols[(col_idx, j)] = Complex64::new(1.0, 0.0);
            }
            let h_cols = self.apply_block(&basis_cols)?;
            h_columns += basis_cols.cols();
            for (j, col_idx) in (start..end).enumerate() {
                h_mat.column_mut(col_idx).copy_from_slice(h_cols.column(j));
            }
        }
        symmetrize_hermitian(&mut h_mat)?;
        Ok((h_mat, h_columns))
    }

    /// Solve for the lowest `nbands` orthonormal eigenpairs of $H_{\mathrm{mixed}}$ ($S = I$),
    /// counting every column actually passed to `apply_block`.
    pub fn solve_eigenpairs(
        &self,
        nbands: usize,
        tol: f64,
        max_iter: usize,
        initial: Option<&ComplexMatrix>,
    ) -> Result<MixedBasisEigenSolve, MixedBasisError> {
        let n = self.space.n_mixed();
        if nbands == 0 || nbands > n {
            return Err(MixedBasisError::Shape(format!(
                "solve_eigenpairs requested {nbands} bands for mixed-basis dimension {n}"
            )));
        }
        if !tol.is_finite() || tol <= 0.0 {
            return Err(MixedBasisError::InvalidConfig(format!(
                "solve_eigenpairs tolerance must be finite and positive, got {tol}"
            )));
        }
        if n <= self.dense_solver_max_dim {
            let (h_mat, mut h_columns) = self.assemble_dense_hamiltonian_counted()?;
            let (mut evals, evecs) = hermitian_eigh(&h_mat)?;
            evals.truncate(nbands);
            let mut u = ComplexMatrix::zeros(n, nbands)?;
            for b in 0..nbands {
                u.column_mut(b).copy_from_slice(evecs.column(b));
            }
            let hu = self.apply_block(&u)?;
            h_columns += u.cols();
            let residuals = compute_residual_norms(&u, &hu, &evals);
            return Ok(MixedBasisEigenSolve {
                eigenvalues: evals,
                eigenvectors: u,
                residuals,
                iterations: 1,
                h_columns,
                restarts: 0,
            });
        }

        self.solve_block_davidson(nbands, tol, max_iter, initial)
    }

    fn solve_block_davidson(
        &self,
        nbands: usize,
        tol: f64,
        max_iter: usize,
        initial: Option<&ComplexMatrix>,
    ) -> Result<MixedBasisEigenSolve, MixedBasisError> {
        let n = self.space.n_mixed();
        let diag = self.diagonal_preconditioner();

        // Build initial orthonormal search basis V.
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| diag[a].total_cmp(&diag[b]).then(a.cmp(&b)));

        let mut v_cols: Vec<Vec<Complex64>> = Vec::new();
        if let Some(init) = initial
            && init.rows() == n
            && init.cols() > 0
        {
            for j in 0..init.cols() {
                let mut col = init.column(j).to_vec();
                if orthonormalize_against(&mut col, &v_cols) {
                    v_cols.push(col);
                }
            }
        }
        let target_init = (nbands * 2).min(n).max(nbands);
        for &idx in &order {
            if v_cols.len() >= target_init {
                break;
            }
            let mut col = vec![Complex64::default(); n];
            col[idx] = Complex64::new(1.0, 0.0);
            if orthonormalize_against(&mut col, &v_cols) {
                v_cols.push(col);
            }
        }
        if v_cols.len() < nbands {
            return Err(MixedBasisError::Shape(format!(
                "could not form {nbands} orthonormal starting vectors in dimension {n}"
            )));
        }

        let mut v = columns_to_matrix(n, &v_cols)?;
        let mut w = self.apply_block(&v)?;
        let mut h_columns = v.cols();
        let mut restarts = 0usize;

        let max_sub = (4 * nbands).max(nbands + 16).min(n);

        for iter in 1..=max_iter.max(1) {
            let m = v.cols();
            let mut h_sub = gemm(&v, MatrixOp::Adjoint, &w, MatrixOp::Identity)?;
            symmetrize_hermitian(&mut h_sub)?;
            let (theta, y_all) = hermitian_eigh(&h_sub)?;

            let mut y_nb = ComplexMatrix::zeros(m, nbands)?;
            for b in 0..nbands {
                y_nb.column_mut(b).copy_from_slice(y_all.column(b));
            }
            let u = gemm(&v, MatrixOp::Identity, &y_nb, MatrixOp::Identity)?;
            let hu = gemm(&w, MatrixOp::Identity, &y_nb, MatrixOp::Identity)?;
            let evals = theta[..nbands].to_vec();
            let residuals = compute_residual_norms(&u, &hu, &evals);
            let max_res = residuals.iter().copied().fold(0.0_f64, f64::max);

            if max_res <= tol {
                return Ok(MixedBasisEigenSolve {
                    eigenvalues: evals,
                    eigenvectors: u,
                    residuals,
                    iterations: iter,
                    h_columns,
                    restarts,
                });
            }

            if iter == max_iter {
                return Err(MixedBasisError::DavidsonDidNotConverge {
                    iterations: iter,
                    max_residual: max_res,
                    tolerance: tol,
                });
            }

            let active: Vec<usize> = (0..nbands).filter(|&b| residuals[b] > tol).collect();

            // Restart subspace if appending active corrections would exceed capacity.
            if m + active.len() > max_sub && m > nbands {
                let keep = (2 * nbands)
                    .min(m)
                    .min(max_sub.saturating_sub(active.len()).max(nbands));
                let mut y_keep = ComplexMatrix::zeros(m, keep)?;
                for b in 0..keep {
                    y_keep.column_mut(b).copy_from_slice(y_all.column(b));
                }
                v = gemm(&v, MatrixOp::Identity, &y_keep, MatrixOp::Identity)?;
                w = gemm(&w, MatrixOp::Identity, &y_keep, MatrixOp::Identity)?;
                restarts += 1;
            }

            // Build preconditioned correction vectors and orthonormalize against V (CGS2).
            let mut basis_vecs: Vec<Vec<Complex64>> =
                (0..v.cols()).map(|j| v.column(j).to_vec()).collect();
            let mut new_cols: Vec<Vec<Complex64>> = Vec::with_capacity(active.len());

            for &b in &active {
                let u_col = u.column(b);
                let hu_col = hu.column(b);
                let eps = evals[b];
                let mut corr = vec![Complex64::default(); n];
                for i in 0..n {
                    let r_i = hu_col[i] - eps * u_col[i];
                    let d = diag[i] - eps;
                    let denom = if d.abs() < 0.5 { 0.5 } else { d };
                    corr[i] = r_i / denom;
                }
                if orthonormalize_against(&mut corr, &basis_vecs) {
                    basis_vecs.push(corr.clone());
                    new_cols.push(corr);
                }
            }

            // Fallback: try raw un-preconditioned residuals if preconditioned ones collapsed.
            if new_cols.is_empty() && v.cols() < n {
                for &b in &active {
                    let u_col = u.column(b);
                    let hu_col = hu.column(b);
                    let eps = evals[b];
                    let mut corr: Vec<Complex64> =
                        (0..n).map(|i| hu_col[i] - eps * u_col[i]).collect();
                    if orthonormalize_against(&mut corr, &basis_vecs) {
                        basis_vecs.push(corr.clone());
                        new_cols.push(corr);
                    }
                }
            }

            if new_cols.is_empty() {
                if max_res <= tol * 10.0 {
                    return Ok(MixedBasisEigenSolve {
                        eigenvalues: evals,
                        eigenvectors: u,
                        residuals,
                        iterations: iter,
                        h_columns,
                        restarts,
                    });
                }
                return Err(MixedBasisError::DavidsonDidNotConverge {
                    iterations: iter,
                    max_residual: max_res,
                    tolerance: tol,
                });
            }

            let t_mat = columns_to_matrix(n, &new_cols)?;
            let wt_mat = self.apply_block(&t_mat)?;
            h_columns += t_mat.cols();
            v = hcat_matrices(&v, &t_mat)?;
            w = hcat_matrices(&w, &wt_mat)?;
        }

        unreachable!()
    }
}

fn compute_residual_norms(u: &ComplexMatrix, hu: &ComplexMatrix, evals: &[f64]) -> Vec<f64> {
    let n = u.rows();
    (0..u.cols())
        .map(|b| {
            let u_col = u.column(b);
            let hu_col = hu.column(b);
            let eps = evals[b];
            let mut sum = 0.0_f64;
            for i in 0..n {
                sum += (hu_col[i] - eps * u_col[i]).norm_sqr();
            }
            sum.sqrt()
        })
        .collect()
}

/// Two-pass Gram-Schmidt orthonormalization of `vec` against `basis`.
/// Returns `true` if `vec` had sufficient independent norm and was normalized.
fn orthonormalize_against(vec: &mut [Complex64], basis: &[Vec<Complex64>]) -> bool {
    let orig_norm = vec.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    if !orig_norm.is_finite() || orig_norm <= 1e-15 {
        return false;
    }
    for _pass in 0..2 {
        for b in basis {
            let mut dot = Complex64::default();
            for (bi, vi) in b.iter().zip(vec.iter()) {
                dot += bi.conj() * vi;
            }
            for (bi, vi) in b.iter().zip(vec.iter_mut()) {
                *vi -= dot * bi;
            }
        }
    }
    let norm = vec.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    if !norm.is_finite() || norm <= 1e-12 * orig_norm || norm <= 1e-14 {
        return false;
    }
    let inv = 1.0 / norm;
    for v in vec.iter_mut() {
        *v *= inv;
    }
    true
}

fn columns_to_matrix(
    rows: usize,
    cols: &[Vec<Complex64>],
) -> Result<ComplexMatrix, MixedBasisError> {
    let mut mat = ComplexMatrix::zeros(rows, cols.len())?;
    for (j, col) in cols.iter().enumerate() {
        mat.column_mut(j).copy_from_slice(col);
    }
    Ok(mat)
}

fn hcat_matrices(a: &ComplexMatrix, b: &ComplexMatrix) -> Result<ComplexMatrix, MixedBasisError> {
    let rows = a.rows();
    if b.rows() != rows {
        return Err(MixedBasisError::Shape("hcat_matrices row mismatch".into()));
    }
    let mut out = ComplexMatrix::zeros(rows, a.cols() + b.cols())?;
    for j in 0..a.cols() {
        out.column_mut(j).copy_from_slice(a.column(j));
    }
    for j in 0..b.cols() {
        out.column_mut(a.cols() + j).copy_from_slice(b.column(j));
    }
    Ok(out)
}

/// Evaluate exact analytic mixed-basis Pulay forces at a single Bloch wavevector $\mathbf{k}$
/// (ADR 0065 §3).
///
/// Full-rank complement ($\lambda_b \le 10^{-24}$ for all dropped modes):
/// $$F_{I,\alpha}^{\mathrm{Pulay}} = +2 w_{\mathbf{k}} \sum_n f_n \sum_{\mu \in I}
///   \operatorname{Im}\!\left[ d_{\mathrm{raw},\mu n}^*
///   \sum_{\mathbf{G} \in \mathcal{G}_{\mathrm{comp}}} (k_\alpha + G_\alpha)\,
///   \tilde{\phi}_{\mu}(\mathbf{k}+\mathbf{G})^*\, r_{\mathrm{comp}}(\mathbf{k}+\mathbf{G}, n) \right].$$
///
/// When non-null modes ($\lambda_b > 10^{-24}$) are truncated:
/// - `TruncationForcePolicy::FailClosed` returns `Err(MixedBasisError::TruncatedBasisForcesRejected)`.
/// - `TruncationForcePolicy::ExactDaleckiiKrein` verifies the spectral gap ratio $> 10^{-6}$
///   and adds the exact Kato / Daleckii–Krein projector-derivative correction $\Delta F^{\mathrm{Pulay,trunc}}$.
pub fn pulay_forces_at_k(
    space: &MixedBasisSpace,
    ham_aug: &Hamiltonian,
    u_mixed: &ComplexMatrix,
    eigenvalues: &[f64],
    occupations: &[f64],
    weight_k: f64,
    policy: TruncationForcePolicy,
) -> Result<Vec<[f64; 3]>, MixedBasisError> {
    let nb = u_mixed.cols();
    if u_mixed.rows() != space.n_mixed()
        || eigenvalues.len() != nb
        || occupations.len() != nb
        || ham_aug.dimension() != space.n_aug()
    {
        return Err(MixedBasisError::Shape(format!(
            "pulay_forces_at_k shape mismatch: u={}x{}, n_mixed={}, evals={}, occ={}, ham={}/{}",
            u_mixed.rows(),
            nb,
            space.n_mixed(),
            eigenvalues.len(),
            occupations.len(),
            ham_aug.dimension(),
            space.n_aug()
        )));
    }
    if !weight_k.is_finite()
        || weight_k < 0.0
        || eigenvalues.iter().any(|x| !x.is_finite())
        || occupations.iter().any(|x| !x.is_finite() || *x < 0.0)
    {
        return Err(MixedBasisError::NonFinite(
            "pulay_forces_at_k received invalid weight, eigenvalue, or occupation".into(),
        ));
    }

    let mut forces = vec![[0.0_f64; 3]; space.n_atoms];
    if space.n_ao_raw == 0 || space.comp_to_aug.is_empty() || nb == 0 {
        return Ok(forces);
    }

    // Check non-null truncated modes.
    let dropped_active: Vec<usize> = space
        .dropped_indices
        .iter()
        .copied()
        .filter(|&b| space.eigs_all[b] > NULL_OVERLAP_FLOOR)
        .collect();

    if !dropped_active.is_empty() {
        let max_dropped_eig = dropped_active
            .iter()
            .map(|&b| space.eigs_all[b])
            .fold(0.0_f64, f64::max);
        match policy {
            TruncationForcePolicy::FailClosed => {
                return Err(MixedBasisError::TruncatedBasisForcesRejected {
                    dropped_modes: dropped_active.len(),
                    max_dropped_eig,
                });
            }
            TruncationForcePolicy::ExactDaleckiiKrein => {
                if let Some(min_kept_eig) = space
                    .kept_indices
                    .iter()
                    .map(|&a| space.eigs_all[a])
                    .reduce(f64::min)
                {
                    let gap_ratio = (min_kept_eig - max_dropped_eig) / min_kept_eig.max(1e-16);
                    if !gap_ratio.is_finite() || gap_ratio <= DALECKII_KREIN_MIN_GAP_RATIO {
                        return Err(MixedBasisError::TruncatedBasisGapTooSmall {
                            min_kept_eig,
                            max_dropped_eig,
                            gap_ratio,
                        });
                    }
                }
            }
        }
    }

    if space.n_ao_kept == 0 {
        return Ok(forces);
    }

    // Lift and apply H_aug ONCE to obtain the complement residual r_comp = (H_aug - eps) psi_aug.
    let psi_aug = space.lift_block(u_mixed)?;
    let mut h_psi_aug = ComplexMatrix::zeros(psi_aug.rows(), nb)?;
    ham_aug.apply_block(&psi_aug, &mut h_psi_aug)?;

    let n_comp = space.comp_to_aug.len();
    let mut r_comp = ComplexMatrix::zeros(n_comp, nb)?;
    for n in 0..nb {
        if occupations[n] == 0.0 {
            continue;
        }
        let eps = eigenvalues[n];
        let psi_col = psi_aug.column(n);
        let h_col = h_psi_aug.column(n);
        let r_col = r_comp.column_mut(n);
        for (ic, &iaug) in space.comp_to_aug.iter().enumerate() {
            r_col[ic] = h_col[iaug] - eps * psi_col[iaug];
        }
    }

    // Extract AO coordinates u_ao (n_ao_kept × nb) and raw AO coordinates d_raw = x_orth * u_ao.
    let mut u_ao = ComplexMatrix::zeros(space.n_ao_kept, nb)?;
    for n in 0..nb {
        u_ao.column_mut(n)
            .copy_from_slice(&u_mixed.column(n)[space.n_pw..]);
    }
    let d_raw = gemm(&space.x_orth, MatrixOp::Identity, &u_ao, MatrixOp::Identity)?;

    // Raw Pulay force: +2 w_k sum_n f_n sum_{mu in I} Im[ d_raw[mu,n]^* sum_{ic} (k+G)_a phi_comp[ic,mu]^* r_comp[ic,n] ].
    let mut q_r_comp = ComplexMatrix::zeros(n_comp, nb)?;
    for axis in [0usize, 1, 2] {
        for (n, &f_n) in occupations.iter().enumerate() {
            if f_n == 0.0 {
                q_r_comp.column_mut(n).fill(Complex64::default());
                continue;
            }
            let r_col = r_comp.column(n);
            let dst = q_r_comp.column_mut(n);
            for ic in 0..n_comp {
                dst[ic] = r_col[ic] * space.comp_momenta[ic][axis];
            }
        }
        // proj[mu, n] = sum_{ic} phi_comp[ic, mu]^* * (k+G)_axis * r_comp[ic, n].
        let proj = gemm(
            &space.phi_comp,
            MatrixOp::Adjoint,
            &q_r_comp,
            MatrixOp::Identity,
        )?;
        for (n, &f_n) in occupations.iter().enumerate() {
            if f_n == 0.0 {
                continue;
            }
            let pref = 2.0 * weight_k * f_n;
            let d_col = d_raw.column(n);
            let p_col = proj.column(n);
            for (mu, &atom_i) in space.ao_atom_index.iter().enumerate() {
                let z = d_col[mu].conj() * p_col[mu];
                forces[atom_i][axis] += pref * z.im;
            }
        }
    }

    // Exact Daleckii-Krein projector-derivative correction when non-null modes were truncated.
    if !dropped_active.is_empty() {
        // d_can = W_chi * u_ao (n_ao_kept × nb), corresponding to canonical basis V_+ Λ_+^{-1/2}.
        let d_can = gemm(&space.w_chi, MatrixOp::Identity, &u_ao, MatrixOp::Identity)?;
        let n_drop = dropped_active.len();

        // Form dropped-eigenvector matrix V_drop (n_ao_raw × n_drop) and overlaps <phi_comp v_b | r_comp[:, n]>.
        let mut v_drop = ComplexMatrix::zeros(space.n_ao_raw, n_drop)?;
        for (jb, &b) in dropped_active.iter().enumerate() {
            v_drop.column_mut(jb).copy_from_slice(space.v_all.column(b));
        }
        let psi_drop = gemm(
            &space.phi_comp,
            MatrixOp::Identity,
            &v_drop,
            MatrixOp::Identity,
        )?;
        let drop_overlaps = gemm(&psi_drop, MatrixOp::Adjoint, &r_comp, MatrixOp::Identity)?;

        // Form kept-eigenvector matrix V_kept (n_ao_raw × n_ao_kept).
        let mut v_kept = ComplexMatrix::zeros(space.n_ao_raw, space.n_ao_kept)?;
        for (ja, &a) in space.kept_indices.iter().enumerate() {
            v_kept.column_mut(ja).copy_from_slice(space.v_all.column(a));
        }

        // Band-summed coupling weight:
        // C[ja, jb] = sum_n (w_k f_n) * d_can[ja, n]^* * drop_overlaps[jb, n] / ((lam_a - lam_b) sqrt(lam_a)).
        let mut c_ab = vec![Complex64::default(); space.n_ao_kept * n_drop];
        for (ja, &a) in space.kept_indices.iter().enumerate() {
            let lam_a = space.eigs_all[a];
            let sqrt_lam_a = lam_a.sqrt();
            for (jb, &b) in dropped_active.iter().enumerate() {
                let lam_b = space.eigs_all[b];
                let denom = (lam_a - lam_b) * sqrt_lam_a;
                let mut acc = Complex64::default();
                for (n, &f_n) in occupations.iter().enumerate() {
                    if f_n == 0.0 {
                        continue;
                    }
                    acc += (weight_k * f_n) * d_can[(ja, n)].conj() * drop_overlaps[(jb, n)];
                }
                c_ab[ja * n_drop + jb] = acc / denom;
            }
        }

        // For each axis alpha, M_alpha = phi_comp^† diag(q_alpha) phi_comp.
        // partial_{R_{I,alpha}} S_tilde = i (P_I M_alpha - M_alpha P_I).
        let mut q_phi = ComplexMatrix::zeros(n_comp, space.n_ao_raw)?;
        for axis in [0usize, 1, 2] {
            for mu in 0..space.n_ao_raw {
                let src = space.phi_comp.column(mu);
                let dst = q_phi.column_mut(mu);
                for ic in 0..n_comp {
                    dst[ic] = src[ic] * space.comp_momenta[ic][axis];
                }
            }
            let m_alpha = gemm(
                &space.phi_comp,
                MatrixOp::Adjoint,
                &q_phi,
                MatrixOp::Identity,
            )?;
            let m_v_drop = gemm(&m_alpha, MatrixOp::Identity, &v_drop, MatrixOp::Identity)?;
            let m_v_kept = gemm(&m_alpha, MatrixOp::Identity, &v_kept, MatrixOp::Identity)?;

            for ja in 0..space.n_ao_kept {
                let va = v_kept.column(ja);
                let m_va = m_v_kept.column(ja);
                for jb in 0..n_drop {
                    let coeff = c_ab[ja * n_drop + jb];
                    if coeff.norm_sqr() == 0.0 {
                        continue;
                    }
                    let vb = v_drop.column(jb);
                    let m_vb = m_v_drop.column(jb);
                    for (mu, &atom_i) in space.ao_atom_index.iter().enumerate() {
                        // Contribution of row/col mu to v_a^† (P_I M - M P_I) v_b:
                        // (va[mu]^* * (M vb)[mu] - (M va)[mu]^* * vb[mu]) * i.
                        let diff = va[mu].conj() * m_vb[mu] - m_va[mu].conj() * vb[mu];
                        let va_ds_vb = Complex64::new(-diff.im, diff.re); // i * diff
                        forces[atom_i][axis] -= 2.0 * (coeff * va_ds_vb).re;
                    }
                }
            }
        }
    }

    if forces.iter().flatten().any(|v| !v.is_finite()) {
        return Err(MixedBasisError::NonFinite(
            "pulay_forces_at_k produced non-finite force".into(),
        ));
    }
    Ok(forces)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hamiltonian::{NonlocalOperator, Species, ionic_local};
    use dft_basis::FftGridSpec;
    use dft_numerics::{Fft3d, FftPlan3d};
    use dft_units::Hartree;
    use dft_upf::{parse_upf, radial::RadialMesh};
    use num_complex::Complex64;

    fn synthetic_upf(z: f64, rc: f64, with_wfc: bool) -> Pseudopotential {
        let points = 241usize;
        let end = 12.0;
        let r0 = 0.015;
        let dx = (1.0_f64 + end / r0).ln() / (points - 1) as f64;
        let r: Vec<f64> = (0..points).map(|i| r0 * (i as f64 * dx).exp_m1()).collect();
        let rab: Vec<f64> = r.iter().map(|&rv| dx * (rv + r0)).collect();
        let fmt = |vals: &[f64]| {
            vals.iter()
                .map(|v| format!("{v:.17e}"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        let local: Vec<f64> = r
            .iter()
            .map(|&rv| {
                if rv == 0.0 {
                    -4.0 * z / (rc * PI.sqrt())
                } else {
                    -2.0 * z * libm::erf(rv / rc) / rv
                }
            })
            .collect();
        let beta1: Vec<f64> = r.iter().map(|&rv| rv * (-rv * rv).exp()).collect();
        let beta2: Vec<f64> = r
            .iter()
            .map(|&rv| rv * rv * (-0.5 * rv * rv).exp())
            .collect();
        let wfc_block = if with_wfc {
            let chi0: Vec<f64> = r.iter().map(|&rv| rv * (-0.7 * rv * rv).exp()).collect();
            let chi1: Vec<f64> = r
                .iter()
                .map(|&rv| rv * rv * (-0.55 * rv * rv).exp())
                .collect();
            format!(
                "<PP_PSWFC><PP_CHI.1 l=\"0\" label=\"s\" occupation=\"2\">{}</PP_CHI.1><PP_CHI.2 l=\"1\" label=\"p\" occupation=\"2\">{}</PP_CHI.2></PP_PSWFC>",
                fmt(&chi0),
                fmt(&chi1)
            )
        } else {
            String::new()
        };
        let nwfc = if with_wfc { 2 } else { 0 };
        let xml = format!(
            r#"<UPF version="2.0.1"><PP_INFO>synthetic</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="Xx" pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PZ" z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="1" l_max_rho="0" l_local="-1" mesh_size="{points}" number_of_wfc="{nwfc}" number_of_proj="2" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH>
<PP_LOCAL>{}</PP_LOCAL>
<PP_NONLOCAL>
<PP_BETA.1 index="1" angular_momentum="0" cutoff_radius="12" cutoff_radius_index="{points}">{}</PP_BETA.1>
<PP_BETA.2 index="2" angular_momentum="1" cutoff_radius="12" cutoff_radius_index="{points}">{}</PP_BETA.2>
<PP_DIJ>2.0 0.0 0.0 4.0</PP_DIJ>
</PP_NONLOCAL>
<PP_RHOATOM>{}</PP_RHOATOM>{wfc_block}</UPF>"#,
            fmt(&r),
            fmt(&rab),
            fmt(&local),
            fmt(&beta1),
            fmt(&beta2),
            fmt(&vec![0.0; points])
        );
        parse_upf(&xml).unwrap()
    }

    fn build_fixed_hamiltonian(
        cell: &Cell,
        basis_aug: &PlaneWaveBasis,
        atoms: &[Atom],
        pp: &Pseudopotential,
    ) -> Hamiltonian {
        let density_basis = basis_aug.density_basis(cell).unwrap();
        let dg = FftGridSpec::new(&density_basis, &density_basis, None).unwrap();
        let dims = dg.dims();
        let grid_aug = FftGridSpec::new(basis_aug, &density_basis, Some(dims)).unwrap();
        let positions: Vec<[f64; 3]> = atoms
            .iter()
            .map(|a| {
                cell.fractional_to_cartesian_bohr(a.fractional_position.map(|x| x.rem_euclid(1.0)))
            })
            .collect();
        let sp = [Species {
            potential: pp,
            positions_bohr: &positions,
        }];
        let ionic_g = ionic_local(&density_basis, cell.volume_bohr3(), &sp).unwrap();
        let mut fft = FftPlan3d::new(dims).unwrap();
        let mut real = Array3::zeros(dims);
        fft.to_real(&dg.scatter(&ionic_g).unwrap(), &mut real)
            .unwrap();
        let v_local = real.mapv(|z| z.re);
        let nl = NonlocalOperator::new(basis_aug, cell.volume_bohr3(), &sp).unwrap();
        Hamiltonian::new_with_grid(basis_aug, grid_aug, v_local, nl).unwrap()
    }

    #[test]
    fn gaussian_analytic_transform_matches_simpson_quadrature() {
        let n = 1001usize;
        let r_max = 18.0;
        let dr = r_max / (n - 1) as f64;
        let r: Vec<f64> = (0..n).map(|i| i as f64 * dr).collect();
        let rab = vec![dr; n];
        let mesh = RadialMesh::new(r.clone(), rab).unwrap();

        for l in 0..=3 {
            for &alpha in &[0.35, 1.1, 2.7] {
                let norm = gaussian_radial_norm(l, alpha).unwrap();
                let chi: Vec<f64> = r
                    .iter()
                    .map(|&rv| norm * rv.powi(l as i32 + 1) * (-alpha * rv * rv).exp())
                    .collect();
                let sq: Vec<f64> = chi.iter().map(|&v| v * v).collect();
                let norm_check = mesh.integrate(&sq).unwrap();
                assert!(
                    (norm_check - 1.0).abs() < 1e-12,
                    "l={l} alpha={alpha}: norm^2={norm_check}"
                );
                for &q in &[0.0, 0.4, 1.7, 4.2, 7.5] {
                    let exact = gaussian_radial_transform(l, alpha, q).unwrap();
                    let numeric = projector_transform(&mesh, l, &chi, q).unwrap();
                    let err = (exact - numeric).abs();
                    assert!(
                        err < 1e-12 * exact.abs().max(1.0),
                        "l={l} alpha={alpha} q={q}: exact={exact} numeric={numeric} err={err:e}"
                    );
                }
            }
        }
    }

    #[test]
    fn isometry_hermiticity_and_generalized_equivalence_dense_and_davidson() {
        let cell =
            Cell::from_user_rows_bohr([[7.5, 0.4, 0.0], [0.2, 7.8, 0.3], [0.0, 0.1, 8.0]]).unwrap();
        let atoms = [
            Atom::new("Xx", [0.12, 0.25, 0.31]),
            Atom::new("Xx", [0.48, 0.55, 0.62]),
        ];
        let pp = synthetic_upf(2.0, 1.1, true);
        let k = [0.2, -0.15, 0.1];
        let basis_pw = PlaneWaveBasis::at_k(&cell, Hartree(1.5), k).unwrap();
        let basis_aug = PlaneWaveBasis::at_k(&cell, Hartree(3.0), k).unwrap();
        let cfg = MixedBasisConfig {
            ecut_aug_ha: 3.0,
            enrichment: AoEnrichmentMode::PswfcRadialDeriv,
            overlap_threshold: 1e-10,
            truncation_force_policy: TruncationForcePolicy::FailClosed,
            dense_solver_max_dim: 1000,
            species_filter: None,
        };
        let mb_species = [MixedBasisSpecies {
            label: "Xx",
            potential: &pp,
        }];
        let space =
            MixedBasisSpace::new(&cell, &basis_pw, &basis_aug, &atoms, &mb_species, &cfg).unwrap();
        assert!(space.n_ao_kept() > 0);
        assert_eq!(space.dropped_indices().len(), 0);

        // Verify Q^† Q = I to < 1e-14.
        let n_m = space.n_mixed();
        let mut eye = ComplexMatrix::zeros(n_m, n_m).unwrap();
        for i in 0..n_m {
            eye[(i, i)] = Complex64::new(1.0, 0.0);
        }
        let q_mat = space.lift_block(&eye).unwrap();
        let q_gram = gemm(&q_mat, MatrixOp::Adjoint, &q_mat, MatrixOp::Identity).unwrap();
        let mut ortho_err = 0.0_f64;
        for j in 0..n_m {
            for i in 0..n_m {
                let target = if i == j { 1.0 } else { 0.0 };
                ortho_err = ortho_err.max((q_gram[(i, j)] - Complex64::new(target, 0.0)).norm());
            }
        }
        assert!(ortho_err < 1e-14, "Q^† Q - I max error {ortho_err:e}");

        // Verify H_mixed = H_mixed^† to < 1e-14.
        let ham_aug = build_fixed_hamiltonian(&cell, &basis_aug, &atoms, &pp);
        let mb_ham_dense = MixedBasisHamiltonian::new(ham_aug, space.clone(), 2000).unwrap();
        let h_dense = mb_ham_dense.assemble_dense_hamiltonian().unwrap();
        let mut herm_err = 0.0_f64;
        for j in 0..n_m {
            for i in 0..=j {
                herm_err = herm_err.max((h_dense[(i, j)] - h_dense[(j, i)].conj()).norm());
            }
        }
        assert!(herm_err < 1e-14, "H_mixed Hermiticity defect {herm_err:e}");

        // Compare against direct raw generalized eigenproblem H_raw c = eps S_raw c via Cholesky/EVD.
        let n_pw = space.n_pw();
        let n_ao = space.n_ao_raw();
        let n_raw = n_pw + n_ao;
        let mut b_raw = ComplexMatrix::zeros(space.n_aug(), n_raw).unwrap();
        for (ipw, &iaug) in space.pw_to_aug().iter().enumerate() {
            b_raw[(iaug, ipw)] = Complex64::new(1.0, 0.0);
        }
        for mu in 0..n_ao {
            for (ic, &iaug) in space.comp_to_aug().iter().enumerate() {
                b_raw[(iaug, n_pw + mu)] = space.phi_comp()[(ic, mu)];
            }
        }
        let mut hb_raw = ComplexMatrix::zeros(space.n_aug(), n_raw).unwrap();
        mb_ham_dense
            .ham_aug()
            .apply_block(&b_raw, &mut hb_raw)
            .unwrap();
        let mut h_raw = gemm(&b_raw, MatrixOp::Adjoint, &hb_raw, MatrixOp::Identity).unwrap();
        let mut s_raw = gemm(&b_raw, MatrixOp::Adjoint, &b_raw, MatrixOp::Identity).unwrap();
        symmetrize_hermitian(&mut h_raw).unwrap();
        symmetrize_hermitian(&mut s_raw).unwrap();
        let (s_eigs, s_vecs) = hermitian_eigh(&s_raw).unwrap();
        let mut s_inv_half = ComplexMatrix::zeros(n_raw, n_raw).unwrap();
        for j in 0..n_raw {
            let inv = 1.0 / s_eigs[j].sqrt();
            for i in 0..n_raw {
                s_inv_half[(i, j)] = s_vecs[(i, j)] * inv;
            }
        }
        let tmp = gemm(&h_raw, MatrixOp::Identity, &s_inv_half, MatrixOp::Identity).unwrap();
        let mut h_std = gemm(&s_inv_half, MatrixOp::Adjoint, &tmp, MatrixOp::Identity).unwrap();
        symmetrize_hermitian(&mut h_std).unwrap();
        let (evals_gen, _) = hermitian_eigh(&h_std).unwrap();

        let nbands = 6;
        let n_mixed = mb_ham_dense.space().n_mixed();
        assert!(
            n_mixed > nbands,
            "forced-dense h_columns regression requires n_mixed ({n_mixed}) > nbands ({nbands})"
        );
        let dense = mb_ham_dense
            .solve_eigenpairs(nbands, 1e-12, 100, None)
            .unwrap();
        assert!(dense.residuals.iter().all(|&r| r < 1e-12));
        assert_eq!(dense.iterations, 1);
        assert_eq!(dense.restarts, 0);
        assert_eq!(
            dense.h_columns,
            n_mixed + nbands,
            "dense solve must count n_mixed ({n_mixed}) assembly columns + nbands ({nbands}) residual columns"
        );
        let evals_dense = dense.eigenvalues;

        // Now force block Davidson (dense_solver_max_dim = 0).
        let ham_aug2 = build_fixed_hamiltonian(&cell, &basis_aug, &atoms, &pp);
        let mb_ham_dav = MixedBasisHamiltonian::new(ham_aug2, space, 0).unwrap();
        let dav = mb_ham_dav
            .solve_eigenpairs(nbands, 1e-12, 200, None)
            .unwrap();
        assert!(dav.iterations >= 1);
        assert!(dav.residuals.iter().all(|&r| r <= 1e-12));
        let expected_init_cols = (2 * nbands).min(n_mixed).max(nbands);
        assert!(
            dav.h_columns >= expected_init_cols,
            "Davidson h_columns ({}) must at least include initial basis ({expected_init_cols})",
            dav.h_columns
        );
        if dav.iterations > 1 {
            assert!(
                dav.h_columns > expected_init_cols,
                "multi-iteration Davidson must count correction H applications beyond initial basis"
            );
        }
        let evals_dav = dav.eigenvalues;

        for b in 0..nbands {
            let err_dense = (evals_dense[b] - evals_gen[b]).abs();
            let err_dav = (evals_dav[b] - evals_gen[b]).abs();
            assert!(
                err_dense < 1e-11,
                "band {b}: dense vs gen err={err_dense:e}"
            );
            assert!(err_dav < 1e-11, "band {b}: dav vs gen err={err_dav:e}");
        }
    }

    #[test]
    fn frozen_hamiltonian_variational_monotonicity_and_zero_ao_and_complete_complement() {
        let cell =
            Cell::from_user_rows_bohr([[7.0, 0.0, 0.0], [0.0, 7.0, 0.0], [0.0, 0.0, 7.0]]).unwrap();
        let atoms = [Atom::new("Xx", [0.15, 0.25, 0.35])];
        let pp = synthetic_upf(2.0, 1.0, true);
        let basis_pw = PlaneWaveBasis::at_k(&cell, Hartree(1.5), [0.0; 3]).unwrap();
        let basis_aug = PlaneWaveBasis::at_k(&cell, Hartree(3.0), [0.0; 3]).unwrap();
        let mb_species = [MixedBasisSpecies {
            label: "Xx",
            potential: &pp,
        }];
        let nbands = 4;

        // Pure aug eigenvalues.
        let ham_aug_ref = build_fixed_hamiltonian(&cell, &basis_aug, &atoms, &pp);
        let n_aug = basis_aug.vectors().len();
        let mut h_aug_dense = ComplexMatrix::zeros(n_aug, n_aug).unwrap();
        for j in 0..n_aug {
            let mut e_j = ComplexMatrix::zeros(n_aug, 1).unwrap();
            e_j[(j, 0)] = Complex64::new(1.0, 0.0);
            let mut y = ComplexMatrix::zeros(n_aug, 1).unwrap();
            ham_aug_ref.apply_block(&e_j, &mut y).unwrap();
            h_aug_dense.column_mut(j).copy_from_slice(y.column(0));
        }
        symmetrize_hermitian(&mut h_aug_dense).unwrap();
        let (evals_aug, _) = hermitian_eigh(&h_aug_dense).unwrap();

        // Zero-AO mixed basis == exact pure PW on aug Hamiltonian.
        let cfg_zero = MixedBasisConfig {
            ecut_aug_ha: 3.0,
            enrichment: AoEnrichmentMode::ContractedGaussian(vec![]),
            overlap_threshold: 1e-10,
            truncation_force_policy: TruncationForcePolicy::FailClosed,
            dense_solver_max_dim: 1000,
            species_filter: None,
        };
        let sp_zero =
            MixedBasisSpace::new(&cell, &basis_pw, &basis_aug, &atoms, &mb_species, &cfg_zero)
                .unwrap();
        assert_eq!(sp_zero.n_ao_kept(), 0);
        let h_zero = MixedBasisHamiltonian::new(
            build_fixed_hamiltonian(&cell, &basis_aug, &atoms, &pp),
            sp_zero.clone(),
            1000,
        )
        .unwrap();
        let solve_zero = h_zero.solve_eigenpairs(nbands, 1e-12, 100, None).unwrap();
        let evals_zero = solve_zero.eigenvalues;
        let u_zero = solve_zero.eigenvectors;
        let f_zero = pulay_forces_at_k(
            &sp_zero,
            h_zero.ham_aug(),
            &u_zero,
            &evals_zero,
            &vec![2.0; nbands],
            1.0,
            TruncationForcePolicy::FailClosed,
        )
        .unwrap();
        assert_eq!(f_zero, vec![[0.0; 3]]);

        // Direct PW block extracted from H_aug_dense.
        let n_pw = sp_zero.n_pw();
        let mut h_pw_block = ComplexMatrix::zeros(n_pw, n_pw).unwrap();
        for (j, &j_aug) in sp_zero.pw_to_aug().iter().enumerate() {
            for (i, &i_aug) in sp_zero.pw_to_aug().iter().enumerate() {
                h_pw_block[(i, j)] = h_aug_dense[(i_aug, j_aug)];
            }
        }
        let (evals_pw, _) = hermitian_eigh(&h_pw_block).unwrap();
        for b in 0..nbands {
            assert!((evals_zero[b] - evals_pw[b]).abs() < 1e-14);
        }

        // Pswfc and PswfcRadialDeriv strict nested variational ordering.
        let cfg_pswfc = MixedBasisConfig {
            ecut_aug_ha: 3.0,
            enrichment: AoEnrichmentMode::Pswfc,
            ..cfg_zero.clone()
        };
        let sp_pswfc = MixedBasisSpace::new(
            &cell,
            &basis_pw,
            &basis_aug,
            &atoms,
            &mb_species,
            &cfg_pswfc,
        )
        .unwrap();
        let h_pswfc = MixedBasisHamiltonian::new(
            build_fixed_hamiltonian(&cell, &basis_aug, &atoms, &pp),
            sp_pswfc,
            1000,
        )
        .unwrap();
        let evals_pswfc = h_pswfc
            .solve_eigenpairs(nbands, 1e-12, 100, None)
            .unwrap()
            .eigenvalues;

        let cfg_deriv = MixedBasisConfig {
            ecut_aug_ha: 3.0,
            enrichment: AoEnrichmentMode::PswfcRadialDeriv,
            ..cfg_zero
        };
        let sp_deriv = MixedBasisSpace::new(
            &cell,
            &basis_pw,
            &basis_aug,
            &atoms,
            &mb_species,
            &cfg_deriv,
        )
        .unwrap();
        let h_deriv = MixedBasisHamiltonian::new(
            build_fixed_hamiltonian(&cell, &basis_aug, &atoms, &pp),
            sp_deriv,
            1000,
        )
        .unwrap();
        let evals_deriv = h_deriv
            .solve_eigenpairs(nbands, 1e-12, 100, None)
            .unwrap()
            .eigenvalues;

        for b in 0..nbands {
            assert!(
                evals_aug[b] <= evals_deriv[b] + 1e-12
                    && evals_deriv[b] <= evals_pswfc[b] + 1e-12
                    && evals_pswfc[b] <= evals_pw[b] + 1e-12,
                "band {b}: aug={} deriv={} pswfc={} pw={}",
                evals_aug[b],
                evals_deriv[b],
                evals_pswfc[b],
                evals_pw[b]
            );
        }

        // Complete-complement limit: construct a space whose chi spans the entire complement (chi = I_comp).
        let n_comp = basis_aug.vectors().len() - basis_pw.vectors().len();
        let mut phi_id = ComplexMatrix::zeros(n_comp, n_comp).unwrap();
        for i in 0..n_comp {
            phi_id[(i, i)] = Complex64::new(1.0, 0.0);
        }
        let mut sp_complete = sp_zero;
        sp_complete.n_ao_raw = n_comp;
        sp_complete.n_ao_kept = n_comp;
        sp_complete.phi_comp = phi_id.clone();
        sp_complete.ao_atom_index = vec![0; n_comp];
        sp_complete.x_orth = phi_id.clone();
        sp_complete.chi = phi_id.clone();
        sp_complete.w_chi = phi_id.clone();
        sp_complete.v_all = phi_id;
        sp_complete.eigs_all = vec![1.0; n_comp];
        sp_complete.kept_indices = (0..n_comp).collect();
        sp_complete.dropped_indices.clear();
        sp_complete.chi_kinetic_diag = sp_complete
            .comp_to_aug
            .iter()
            .map(|&i| 0.5 * basis_aug.momenta()[i].norm_squared)
            .collect();
        let h_comp = MixedBasisHamiltonian::new(
            build_fixed_hamiltonian(&cell, &basis_aug, &atoms, &pp),
            sp_complete.clone(),
            1000,
        )
        .unwrap();
        let solve_comp = h_comp.solve_eigenpairs(nbands, 1e-12, 100, None).unwrap();
        let evals_comp = solve_comp.eigenvalues;
        let u_comp = solve_comp.eigenvectors;
        for b in 0..nbands {
            assert!(
                (evals_comp[b] - evals_aug[b]).abs() < 1e-12,
                "complete complement band {b}: {} vs {}",
                evals_comp[b],
                evals_aug[b]
            );
        }
        let f_comp = pulay_forces_at_k(
            &sp_complete,
            h_comp.ham_aug(),
            &u_comp,
            &evals_comp,
            &vec![2.0; nbands],
            1.0,
            TruncationForcePolicy::FailClosed,
        )
        .unwrap();
        let max_f = f_comp
            .iter()
            .flatten()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_f < 1e-12,
            "complete-complement Pulay force must vanish, got {max_f:e}"
        );
    }

    #[test]
    fn truncated_daleckii_krein_pulay_force_matches_fixed_h_central_fd_and_fail_closed_rejects() {
        let cell =
            Cell::from_user_rows_bohr([[7.5, 0.3, 0.0], [0.0, 7.8, 0.2], [0.1, 0.0, 8.0]]).unwrap();
        let pp = synthetic_upf(2.0, 1.0, false);
        let k = [0.15, -0.1, 0.05];
        let basis_pw = PlaneWaveBasis::at_k(&cell, Hartree(1.5), k).unwrap();
        let basis_aug = PlaneWaveBasis::at_k(&cell, Hartree(3.2), k).unwrap();
        let mb_species = [MixedBasisSpecies {
            label: "Xx",
            potential: &pp,
        }];

        // Two close atoms with two nearly-dependent s-Gaussian shells so one Gram mode
        // sits cleanly below overlap_threshold while remaining well separated from kept modes.
        let base_atoms = [
            Atom::new("Xx", [0.22, 0.31, 0.40]),
            Atom::new("Xx", [0.38, 0.36, 0.44]),
        ];

        // Build ONE frozen H_aug (held strictly fixed while moving AO centers in FD!).
        let ham_frozen = build_fixed_hamiltonian(&cell, &basis_aug, &base_atoms, &pp);

        // Inspect raw Gram eigenvalues first to pick an unambiguous truncation cut.
        let shells = vec![
            GaussianShellSpec {
                species: "Xx".into(),
                l: 0,
                alpha_bohr_inv2: 0.45,
            },
            GaussianShellSpec {
                species: "Xx".into(),
                l: 0,
                alpha_bohr_inv2: 0.50,
            },
            GaussianShellSpec {
                species: "Xx".into(),
                l: 1,
                alpha_bohr_inv2: 0.65,
            },
        ];
        let probe_cfg = MixedBasisConfig {
            ecut_aug_ha: 3.2,
            enrichment: AoEnrichmentMode::ContractedGaussian(shells.clone()),
            overlap_threshold: 1e-14,
            truncation_force_policy: TruncationForcePolicy::FailClosed,
            dense_solver_max_dim: 2000,
            species_filter: None,
        };
        let probe = MixedBasisSpace::new(
            &cell,
            &basis_pw,
            &basis_aug,
            &base_atoms,
            &mb_species,
            &probe_cfg,
        )
        .unwrap();
        // Cut strictly between the 2 smallest eigenvalues and the rest so truncation is active & well-gapped.
        assert!(probe.eigs_all().len() >= 4);
        let cut = 0.5 * (probe.eigs_all()[1] + probe.eigs_all()[2]);
        assert!(probe.eigs_all()[1] > 1e-12);
        assert!((probe.eigs_all()[2] - probe.eigs_all()[1]) / probe.eigs_all()[2] > 1e-3);

        let cfg_fail = MixedBasisConfig {
            overlap_threshold: cut,
            truncation_force_policy: TruncationForcePolicy::FailClosed,
            ..probe_cfg.clone()
        };
        let cfg_dk = MixedBasisConfig {
            overlap_threshold: cut,
            truncation_force_policy: TruncationForcePolicy::ExactDaleckiiKrein,
            ..probe_cfg
        };

        let space0 = MixedBasisSpace::new(
            &cell,
            &basis_pw,
            &basis_aug,
            &base_atoms,
            &mb_species,
            &cfg_dk,
        )
        .unwrap();
        assert_eq!(space0.dropped_indices().len(), 2);

        let occ = [2.0, 2.0, 1.3];
        let nbands = occ.len();
        let weight_k = 0.75;

        let eval_fixed_h_energy =
            |atoms: &[Atom]| -> (f64, MixedBasisSpace, Vec<f64>, ComplexMatrix) {
                let sp =
                    MixedBasisSpace::new(&cell, &basis_pw, &basis_aug, atoms, &mb_species, &cfg_dk)
                        .unwrap();
                let h_fixed = build_fixed_hamiltonian(&cell, &basis_aug, &base_atoms, &pp);
                let mb = MixedBasisHamiltonian::new(h_fixed, sp.clone(), 2000).unwrap();
                let solve = mb.solve_eigenpairs(nbands, 1e-13, 100, None).unwrap();
                let evals = solve.eigenvalues;
                let u = solve.eigenvectors;
                let e = weight_k * evals.iter().zip(&occ).map(|(ev, f)| ev * f).sum::<f64>();
                (e, sp, evals, u)
            };

        let (_, sp0, evals0, u0) = eval_fixed_h_energy(&base_atoms);

        // 1) Default FailClosed must reject truncated basis forces.
        let rejected = pulay_forces_at_k(
            &sp0,
            &ham_frozen,
            &u0,
            &evals0,
            &occ,
            weight_k,
            cfg_fail.truncation_force_policy,
        );
        assert!(
            matches!(
                rejected,
                Err(MixedBasisError::TruncatedBasisForcesRejected { .. })
            ),
            "expected TruncatedBasisForcesRejected, got {rejected:?}"
        );

        // 2) ExactDaleckiiKrein must match fixed-H central FD to < 1e-9 Ha/Bohr.
        let f_dk = pulay_forces_at_k(
            &sp0,
            &ham_frozen,
            &u0,
            &evals0,
            &occ,
            weight_k,
            TruncationForcePolicy::ExactDaleckiiKrein,
        )
        .unwrap();

        let h = 1e-5_f64;
        let mut max_err = 0.0_f64;
        let mut max_mag = 0.0_f64;
        for atom_i in 0..base_atoms.len() {
            for axis in 0..3 {
                let mut cart_delta = [0.0; 3];
                cart_delta[axis] = h;
                let frac_delta = cell.cartesian_bohr_to_fractional(cart_delta);

                let mut atoms_p = base_atoms.clone();
                let mut atoms_m = base_atoms.clone();
                for (a, &df) in frac_delta.iter().enumerate() {
                    atoms_p[atom_i].fractional_position[a] += df;
                    atoms_m[atom_i].fractional_position[a] -= df;
                }
                let (ep, _, _, _) = eval_fixed_h_energy(&atoms_p);
                let (em, _, _, _) = eval_fixed_h_energy(&atoms_m);
                let f_fd = -(ep - em) / (2.0 * h);
                let err = (f_dk[atom_i][axis] - f_fd).abs();
                max_err = max_err.max(err);
                max_mag = max_mag.max(f_fd.abs());
            }
        }
        assert!(
            max_mag > 1e-4,
            "expected non-trivial Pulay force, max_mag={max_mag:e}"
        );
        assert!(
            max_err < 1e-9,
            "Daleckii-Krein truncated Pulay force vs FD max error {max_err:e} Ha/Bohr >= 1e-9"
        );
    }
}
