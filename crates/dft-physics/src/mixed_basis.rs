//! Joint variational plane-wave + PW-orthogonalized atomic-orbital (PW + AO)
//! mixed-basis operator, orthonormal eigensolver, and exact analytic Pulay force
//! evaluator (ADR 0065).
//!
//! All quantities use Hartree atomic units ($\hbar = m_e = e = 1$: Bohr, Hartree,
//! cell volume $\Omega$).

use crate::hamiltonian::{Hamiltonian, HamiltonianError, NonlocalOperator};
use dft_basis::{DualGridError, GridTransfer, PlaneWaveBasis};
use dft_geometry::{Atom, Cell};
use dft_mpi::{Collective, MpiError};
use dft_numerics::linalg::{ComplexMatrix, LinalgError, MatrixOp, gemm, hermitian_eigh};
use dft_numerics::pool::WorkerPool;
use dft_numerics::real::{RealGemmWorkspace, RealMatrix, RealOp};
use dft_numerics::{Fft3d, FftError, FftPlan3d, SpherePattern};
use dft_solvers::ref_davidson::{Options as RefDavidsonOptions, Record as RefDavidsonRecord};
use dft_solvers::ref_davidson_complex::{self, DistributedComplexOperator};
use dft_solvers::{LinearOperator, SolverError};
use dft_upf::Pseudopotential;
use dft_upf::radial::{
    RADIAL_TABLE_POINTS, RADIAL_TABLE_STEP, RadialError, RadialEvenRule, RadialTransformTable,
    projector_transform, projector_transform_with_rule, real_spherical_harmonics_upto,
};
use ndarray::Array3;
use num_complex::Complex64;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::Arc;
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
    #[error(transparent)]
    Fft(#[from] FftError),
    #[error(transparent)]
    DualGrid(#[from] DualGridError),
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

/// Exact bit-level radial inputs for one species' `PP_PSWFC` channels (`l <= 3`),
/// including `PP_R`, `PP_RAB`, angular momenta, and `PP_PSWFC` values.
#[derive(Clone, Debug, PartialEq, Eq)]
struct SpeciesRadialStartKey {
    r_bits: Vec<u64>,
    rab_bits: Vec<u64>,
    wfcs: Vec<(usize, Vec<u64>)>,
}

/// Cross-k radial Bessel transform cache for `PP_PSWFC` atomic wavefunctions.
///
/// Built once per SCF setup across all k-points using the GK14 8-point Lagrange
/// `RadialTransformTable` (`step = 0.005 Bohr^-1`, distributed across MPI ranks),
/// avoiding repeated per-k radial mesh quadrature for multi-k meshes (#141).
#[derive(Clone, Debug)]
pub struct MixedBasisRadialCache {
    /// Per species label: list of tables matching `build_species_channels` /
    /// `build_atomic_start_basis_distributed` valid `PP_PSWFC` channel order.
    tables: HashMap<String, Vec<RadialTransformTable>>,
}

impl MixedBasisRadialCache {
    /// Build a shared cross-k radial table covering `0 <= q <= q_max` for every
    /// valid `PP_PSWFC` channel (`l <= 3`, `norm_sq > 1e-30`) in `species`.
    /// Node quadratures are split evenly across MPI ranks in deterministic sorted
    /// species order and gathered once via `allgatherv_f64`.
    pub fn build_distributed<K: Collective>(
        comm: &K,
        species: &[MixedBasisSpecies<'_>],
        q_max: f64,
    ) -> Result<Self, MixedBasisError> {
        let mut sorted: Vec<&MixedBasisSpecies<'_>> = species.iter().collect();
        sorted.sort_by_key(|s| s.label);
        let nodes = RadialTransformTable::nodes(q_max, RADIAL_TABLE_STEP, RADIAL_TABLE_POINTS)?;
        let ranks = comm.size();
        let rank = comm.rank();
        let counts = dft_mpi::block_counts(nodes, ranks);
        let disps = dft_mpi::block_displacements(&counts);
        let my_n0 = disps[rank];
        let my_n1 = my_n0 + counts[rank];

        let mut tables = HashMap::with_capacity(sorted.len());
        for sp in sorted {
            let mesh = sp.potential.mesh();
            let mut sp_tables = Vec::new();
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
                let chi_hat: Vec<f64> = wfc.radial_times_r.iter().map(|&v| v * inv_norm).collect();
                let mut my_vals = Vec::with_capacity(my_n1 - my_n0);
                let mut local_err: Option<MixedBasisError> = None;
                for i in my_n0..my_n1 {
                    match projector_transform_with_rule(
                        mesh,
                        wfc.l,
                        &chi_hat,
                        i as f64 * RADIAL_TABLE_STEP,
                        RadialEvenRule::Simpson3_8,
                    ) {
                        Ok(v) => my_vals.push(v),
                        Err(e) => {
                            local_err = Some(e.into());
                            my_vals.resize(my_n1 - my_n0, 0.0);
                            break;
                        }
                    }
                }
                let all_vals = if ranks > 1 {
                    let mut err_flag = [0.0_f64];
                    comm.tree_sum_f64(&[f64::from(local_err.is_some())], &mut err_flag)
                        .map_err(|e| MixedBasisError::Shape(format!("radial_cache agree: {e}")))?;
                    if let Some(e) = local_err {
                        return Err(e);
                    }
                    if err_flag[0] != 0.0 {
                        return Err(MixedBasisError::NonFinite(
                            "radial_cache transform failed on another MPI rank".into(),
                        ));
                    }
                    let mut gathered = vec![0.0_f64; nodes];
                    comm.allgatherv_f64(&my_vals, &counts, &mut gathered)
                        .map_err(|e| MixedBasisError::Shape(format!("radial_cache gather: {e}")))?;
                    gathered
                } else {
                    if let Some(e) = local_err {
                        return Err(e);
                    }
                    my_vals
                };
                let table = RadialTransformTable::from_nodes(
                    wfc.l,
                    q_max,
                    RADIAL_TABLE_STEP,
                    RADIAL_TABLE_POINTS,
                    all_vals,
                )?;
                sp_tables.push(table);
            }
            tables.insert(sp.label.to_owned(), sp_tables);
        }
        Ok(Self { tables })
    }

    fn table_for(&self, label: &str, chan_idx: usize) -> Option<&RadialTransformTable> {
        self.tables.get(label)?.get(chan_idx)
    }
}

/// Provenance key certifying that [`MixedBasisSpace::phi_comp`] matches the exact
/// `PP_PSWFC` atomic-start complement matrix (cell, atoms, `PP_R`, `PP_RAB`, `PP_PSWFC`,
/// normalization, phase, column order, and row split) and may be reused without
/// recomputing radial Bessel quadrature.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PhiCompStartKey {
    cell_columns_bits: [[u64; 3]; 3],
    atoms: Vec<(String, [u64; 3])>,
    species_radial: std::collections::BTreeMap<String, SpeciesRadialStartKey>,
    n_comp: usize,
    n_ao_raw: usize,
    used_radial_cache: bool,
}

impl PhiCompStartKey {
    fn from_inputs(
        cell: &Cell,
        atoms: &[Atom],
        species: &[MixedBasisSpecies<'_>],
        n_comp: usize,
        n_ao_raw: usize,
        used_radial_cache: bool,
    ) -> Self {
        let cols = cell.lattice_columns_bohr();
        let cell_columns_bits = [
            [
                cols[0][0].to_bits(),
                cols[0][1].to_bits(),
                cols[0][2].to_bits(),
            ],
            [
                cols[1][0].to_bits(),
                cols[1][1].to_bits(),
                cols[1][2].to_bits(),
            ],
            [
                cols[2][0].to_bits(),
                cols[2][1].to_bits(),
                cols[2][2].to_bits(),
            ],
        ];
        let atoms_key = atoms
            .iter()
            .map(|a| {
                (
                    a.species.clone(),
                    [
                        a.fractional_position[0].to_bits(),
                        a.fractional_position[1].to_bits(),
                        a.fractional_position[2].to_bits(),
                    ],
                )
            })
            .collect();
        // Use last-wins BTreeMap insertion matching `species_channels.insert(sp.label, chans)`.
        let mut species_radial = std::collections::BTreeMap::new();
        for sp in species {
            let mesh = sp.potential.mesh();
            let r_bits: Vec<u64> = mesh.r().iter().map(|&v| v.to_bits()).collect();
            let rab_bits: Vec<u64> = mesh.rab().iter().map(|&v| v.to_bits()).collect();
            let mut wfcs = Vec::new();
            for wfc in sp.potential.atomic_wavefunctions().unwrap_or(&[]) {
                if wfc.l > 3 {
                    continue;
                }
                let vals: Vec<u64> = wfc.radial_times_r.iter().map(|&v| v.to_bits()).collect();
                wfcs.push((wfc.l, vals));
            }
            species_radial.insert(
                sp.label.to_owned(),
                SpeciesRadialStartKey {
                    r_bits,
                    rab_bits,
                    wfcs,
                },
            );
        }
        Self {
            cell_columns_bits,
            atoms: atoms_key,
            species_radial,
            n_comp,
            n_ao_raw,
            used_radial_cache,
        }
    }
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
    /// Present only when `phi_comp` was built from unfiltered `AoEnrichmentMode::Pswfc`
    /// and matches `build_atomic_start_basis_distributed`'s normalization, phase, column
    /// order, and row split identically.
    phi_comp_start_key: Option<PhiCompStartKey>,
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

fn projector_transform_slope(
    mesh: &dft_upf::radial::RadialMesh,
    l: usize,
    radial_times_r: &[f64],
    q: f64,
) -> Result<f64, MixedBasisError> {
    if radial_times_r.len() != mesh.r().len() {
        return Err(MixedBasisError::Shape(
            "radial channel length does not match mesh length".into(),
        ));
    }
    let values: Vec<f64> = mesh
        .r()
        .iter()
        .zip(radial_times_r)
        .map(|(&r, &u)| Ok(r * r * u * crate::stress::bessel_prime(l, q * r)?))
        .collect::<Result<Vec<_>, RadialError>>()?;
    let slope = 4.0 * PI * mesh.integrate(&values)?;
    if !slope.is_finite() {
        return Err(MixedBasisError::NonFinite(
            "projector_transform_slope produced non-finite value".into(),
        ));
    }
    Ok(slope)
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

    /// Evaluate `(f(q), df/dq)` for exact frozen-Miller Pulay strain derivatives.
    fn eval_with_slope(&self, q: f64) -> Result<(f64, f64), MixedBasisError> {
        match self {
            Self::Pswfc { mesh, l, chi_hat } => Ok((
                projector_transform(mesh, *l, chi_hat, q)?,
                projector_transform_slope(mesh, *l, chi_hat, q)?,
            )),
            Self::PswfcDeriv {
                mesh,
                l,
                chi_hat,
                r_times_chi_hat,
            } => {
                let f_val = projector_transform(mesh, *l, chi_hat, q)?;
                let f_slope = projector_transform_slope(mesh, *l, chi_hat, q)?;
                let j_next = projector_transform(mesh, *l + 1, r_times_chi_hat, q)?;
                let j_next_slope = projector_transform_slope(mesh, *l + 1, r_times_chi_hat, q)?;
                let shift = *l as f64 + 1.5;
                let scale = shift.sqrt();
                let val = (-shift * f_val + q * j_next) / scale;
                let slope = (-shift * f_slope + j_next + q * j_next_slope) / scale;
                if !val.is_finite() || !slope.is_finite() {
                    return Err(MixedBasisError::NonFinite(
                        "pswfc_radial_deriv slope produced non-finite value".into(),
                    ));
                }
                Ok((val, slope))
            }
            Self::Gaussian { l, alpha } => {
                let val = gaussian_radial_transform(*l, *alpha, q)?;
                let slope = if *l == 0 {
                    val * (-q / (2.0 * *alpha))
                } else if q > 0.0 {
                    val * (*l as f64 / q - q / (2.0 * *alpha))
                } else if *l == 1 {
                    let norm = gaussian_radial_norm(1, *alpha)?;
                    0.5 * PI * PI.sqrt() * norm / alpha.powf(2.5)
                } else {
                    0.0
                };
                if !slope.is_finite() {
                    return Err(MixedBasisError::NonFinite(
                        "gaussian_radial_transform slope produced non-finite value".into(),
                    ));
                }
                Ok((val, slope))
            }
        }
    }
}

fn build_species_channels<'a>(
    species: &[MixedBasisSpecies<'a>],
    config: &MixedBasisConfig,
) -> Result<HashMap<&'a str, Vec<RadialChannel<'a>>>, MixedBasisError> {
    let mut species_channels: HashMap<&'a str, Vec<RadialChannel<'a>>> = HashMap::new();
    for sp in species {
        let allowed = config
            .species_filter
            .as_ref()
            .is_none_or(|list| list.iter().any(|s| s == sp.label));
        let mut chans = Vec::new();
        if allowed {
            match &config.enrichment {
                AoEnrichmentMode::Pswfc | AoEnrichmentMode::PswfcRadialDeriv => {
                    let add_deriv = matches!(config.enrichment, AoEnrichmentMode::PswfcRadialDeriv);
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
    Ok(species_channels)
}

pub(crate) fn symmetrize_hermitian(mat: &mut ComplexMatrix) -> Result<(), MixedBasisError> {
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

/// Assemble the Fourier-space atomic-orbital matrix `(n_g × n_ao_raw)` on an arbitrary
/// set of Cartesian momenta `momenta` (with precomputed squared norms `q2`) and return
/// `(phi, ao_atom_index)` in input-atom / channel / `m = -l..=l` order.
/// When `comm.size() > 1`, unique `|G|^2` radial Bessel transforms are split evenly across
/// MPI ranks in deterministic sorted-species order and gathered with `allgatherv_f64`.
#[allow(clippy::too_many_arguments)]
fn assemble_atomic_matrix_distributed<K: Collective>(
    comm: &K,
    cell: &Cell,
    momenta: &[[f64; 3]],
    q2: &[f64],
    atoms: &[Atom],
    species_channels: &HashMap<&str, Vec<RadialChannel<'_>>>,
    radial_cache: Option<&MixedBasisRadialCache>,
) -> Result<(ComplexMatrix, Vec<usize>), MixedBasisError> {
    let n_g = momenta.len();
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

    let volume = cell.volume_bohr3();
    if !volume.is_finite() || volume <= 0.0 {
        return Err(MixedBasisError::InvalidConfig(
            "cell volume must be finite and positive".into(),
        ));
    }
    if n_ao_raw == 0 || n_g == 0 {
        return Ok((ComplexMatrix::zeros(n_g, n_ao_raw)?, Vec::new()));
    }

    let inv_sqrt_vol = 1.0 / volume.sqrt();
    let stride = max_l.map_or(0, |l| (l + 1) * (l + 1));
    let mut harmonics = vec![0.0_f64; stride * n_g];
    if let Some(lmax) = max_l {
        for ig in 0..n_g {
            if q2[ig] > 0.0 {
                real_spherical_harmonics_upto(
                    lmax,
                    momenta[ig],
                    &mut harmonics[ig * stride..(ig + 1) * stride],
                )?;
            } else {
                harmonics[ig * stride] = 1.0 / (4.0 * PI).sqrt();
            }
        }
    }

    // Deduplicate unique |q|^2 shells in deterministic first-appearance order.
    let mut unique_q: Vec<f64> = Vec::new();
    let mut g_to_shell = vec![0usize; n_g];
    let mut shell_map: HashMap<u64, usize> = HashMap::new();
    for (ig, &q2_val) in q2.iter().enumerate() {
        let bits = q2_val.to_bits();
        let sid = match shell_map.get(&bits) {
            Some(&id) => id,
            None => {
                let id = unique_q.len();
                unique_q.push(q2_val.sqrt());
                shell_map.insert(bits, id);
                id
            }
        };
        g_to_shell[ig] = sid;
    }

    let ranks = comm.size();
    let rank = comm.rank();
    let shell_counts = dft_mpi::block_counts(unique_q.len(), ranks);
    let shell_disps = dft_mpi::block_displacements(&shell_counts);
    let my_s0 = shell_disps[rank];
    let my_s1 = my_s0 + shell_counts[rank];

    // Deterministic sorted species iteration so every MPI rank executes identical collectives.
    let mut sorted_labels: Vec<&str> = species_channels.keys().copied().collect();
    sorted_labels.sort_unstable();

    let mut species_radial_y: HashMap<&str, Vec<(usize, Vec<f64>)>> = HashMap::new();
    for label in sorted_labels {
        let chans = &species_channels[label];
        let mut per_chan = Vec::with_capacity(chans.len());
        for (ci, ch) in chans.iter().enumerate() {
            let l = ch.l();
            let ms = 2 * l + 1;
            let cached_table = if matches!(ch, RadialChannel::Pswfc { .. }) {
                radial_cache.and_then(|c| c.table_for(label, ci))
            } else {
                None
            };
            let radial_by_shell = if let Some(table) = cached_table {
                let mut all_radial = Vec::with_capacity(unique_q.len());
                for &q in &unique_q {
                    let v = match table.eval(q) {
                        Some(val) => val,
                        None => ch.eval(q)?,
                    };
                    all_radial.push(v * inv_sqrt_vol);
                }
                all_radial
            } else {
                let mut my_radial = Vec::with_capacity(my_s1 - my_s0);
                let mut local_err: Option<MixedBasisError> = None;
                for &q in &unique_q[my_s0..my_s1] {
                    match ch.eval(q) {
                        Ok(v) => my_radial.push(v * inv_sqrt_vol),
                        Err(e) => {
                            local_err = Some(e);
                            my_radial.resize(my_s1 - my_s0, 0.0);
                            break;
                        }
                    }
                }
                if ranks > 1 {
                    let mut err_flag = [0.0_f64];
                    comm.tree_sum_f64(&[f64::from(local_err.is_some())], &mut err_flag)
                        .map_err(|e| {
                            MixedBasisError::Shape(format!("assemble_atomic agree: {e}"))
                        })?;
                    if let Some(e) = local_err {
                        return Err(e);
                    }
                    if err_flag[0] != 0.0 {
                        return Err(MixedBasisError::NonFinite(
                            "radial transform failed on another MPI rank".into(),
                        ));
                    }
                    let mut all_radial = vec![0.0_f64; unique_q.len()];
                    comm.allgatherv_f64(&my_radial, &shell_counts, &mut all_radial)
                        .map_err(|e| {
                            MixedBasisError::Shape(format!("assemble_atomic gather: {e}"))
                        })?;
                    all_radial
                } else {
                    if let Some(e) = local_err {
                        return Err(e);
                    }
                    my_radial
                }
            };

            let mut ry = vec![0.0_f64; ms * n_g];
            for ig in 0..n_g {
                let radial = radial_by_shell[g_to_shell[ig]];
                for (mi, m) in (-(l as isize)..=l as isize).enumerate() {
                    let y = if q2[ig] == 0.0 {
                        if l == 0 { 1.0 / (4.0 * PI).sqrt() } else { 0.0 }
                    } else {
                        harmonics[ig * stride + (l * l + l).wrapping_add_signed(m)]
                    };
                    ry[mi * n_g + ig] = radial * y;
                }
            }
            per_chan.push((l, ry));
        }
        species_radial_y.insert(label, per_chan);
    }

    let mut phi = ComplexMatrix::zeros(n_g, n_ao_raw)?;
    let mut ao_atom_index = Vec::with_capacity(n_ao_raw);
    let mut col_idx = 0usize;
    let mut phases = vec![Complex64::default(); n_g];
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
        for (ph, q_vec) in phases.iter_mut().zip(momenta) {
            let angle = q_vec[0] * pos[0] + q_vec[1] * pos[1] + q_vec[2] * pos[2];
            *ph = Complex64::from_polar(1.0, -angle);
        }
        for (l, ry) in chans {
            let prefactor = Complex64::new(0.0, -1.0).powu(*l as u32);
            let ms = 2 * l + 1;
            for mi in 0..ms {
                let ry_slice = &ry[mi * n_g..(mi + 1) * n_g];
                let col = phi.column_mut(col_idx);
                for ig in 0..n_g {
                    col[ig] = prefactor * phases[ig] * ry_slice[ig];
                }
                ao_atom_index.push(atom_idx);
                col_idx += 1;
            }
        }
    }
    debug_assert_eq!(col_idx, n_ao_raw);
    Ok((phi, ao_atom_index))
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
        Self::new_distributed(
            &SerialLocal,
            cell,
            basis_pw,
            basis_aug,
            atoms,
            species,
            config,
        )
    }

    /// MPI-distributed counterpart of [`Self::new`] that splits radial Bessel transforms
    /// across `comm` ranks while returning the exact same replicated `MixedBasisSpace`.
    pub fn new_distributed<K: Collective>(
        comm: &K,
        cell: &Cell,
        basis_pw: &PlaneWaveBasis,
        basis_aug: &PlaneWaveBasis,
        atoms: &[Atom],
        species: &[MixedBasisSpecies<'_>],
        config: &MixedBasisConfig,
    ) -> Result<Self, MixedBasisError> {
        Self::new_distributed_with_radial_cache(
            comm, cell, basis_pw, basis_aug, atoms, species, config, None,
        )
    }

    /// MPI-distributed constructor optionally reusing a precomputed cross-k
    /// [`MixedBasisRadialCache`] to avoid per-k radial Bessel quadrature (#141).
    #[allow(clippy::too_many_arguments)]
    pub fn new_distributed_with_radial_cache<K: Collective>(
        comm: &K,
        cell: &Cell,
        basis_pw: &PlaneWaveBasis,
        basis_aug: &PlaneWaveBasis,
        atoms: &[Atom],
        species: &[MixedBasisSpecies<'_>],
        config: &MixedBasisConfig,
        radial_cache: Option<&MixedBasisRadialCache>,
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
        let species_channels = build_species_channels(species, config)?;

        // Assemble phi_comp (n_comp × n_ao_raw) in input-atom order.
        let use_cache =
            radial_cache.filter(|_| matches!(config.enrichment, AoEnrichmentMode::Pswfc));
        let (phi_comp, ao_atom_index) = assemble_atomic_matrix_distributed(
            comm,
            cell,
            &comp_momenta,
            &comp_q2,
            atoms,
            &species_channels,
            use_cache,
        )?;
        let n_ao_raw = phi_comp.cols();
        let phi_comp_start_key = (matches!(config.enrichment, AoEnrichmentMode::Pswfc)
            && config.species_filter.is_none())
        .then(|| {
            PhiCompStartKey::from_inputs(
                cell,
                atoms,
                species,
                n_comp,
                n_ao_raw,
                use_cache.is_some(),
            )
        });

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
                phi_comp_start_key,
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
                phi_comp_start_key,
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
            phi_comp_start_key,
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

    pub(crate) fn comp_momenta(&self) -> &[[f64; 3]] {
        &self.comp_momenta
    }

    pub(crate) fn v_all(&self) -> &ComplexMatrix {
        &self.v_all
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

    /// Build an orthonormal starting subspace in the mixed basis from UPF `PP_PSWFC`
    /// atomic wavefunctions projected onto $Q$, padded with lowest-kinetic PW vectors
    /// when fewer than `nbands` independent atomic orbitals exist.
    ///
    /// Returns `(start_basis, used_atomic)` where `start_basis` has shape
    /// `n_mixed × m` (`nbands <= m <= n_mixed`) with orthonormal columns.
    pub fn build_atomic_start_basis(
        &self,
        cell: &Cell,
        basis_pw: &PlaneWaveBasis,
        atoms: &[Atom],
        species: &[MixedBasisSpecies<'_>],
        nbands: usize,
    ) -> Result<(ComplexMatrix, bool), MixedBasisError> {
        self.build_atomic_start_basis_distributed(
            &SerialLocal,
            cell,
            basis_pw,
            atoms,
            species,
            nbands,
        )
    }

    /// MPI-distributed counterpart of [`Self::build_atomic_start_basis`].
    pub fn build_atomic_start_basis_distributed<K: Collective>(
        &self,
        comm: &K,
        cell: &Cell,
        basis_pw: &PlaneWaveBasis,
        atoms: &[Atom],
        species: &[MixedBasisSpecies<'_>],
        nbands: usize,
    ) -> Result<(ComplexMatrix, bool), MixedBasisError> {
        self.build_atomic_start_basis_distributed_inner(
            comm, cell, basis_pw, atoms, species, nbands, true, None,
        )
    }

    /// MPI-distributed atomic start basis optionally reusing a cross-k
    /// [`MixedBasisRadialCache`] (#141).
    #[allow(clippy::too_many_arguments)]
    pub fn build_atomic_start_basis_distributed_with_radial_cache<K: Collective>(
        &self,
        comm: &K,
        cell: &Cell,
        basis_pw: &PlaneWaveBasis,
        atoms: &[Atom],
        species: &[MixedBasisSpecies<'_>],
        nbands: usize,
        radial_cache: Option<&MixedBasisRadialCache>,
    ) -> Result<(ComplexMatrix, bool), MixedBasisError> {
        self.build_atomic_start_basis_distributed_inner(
            comm,
            cell,
            basis_pw,
            atoms,
            species,
            nbands,
            true,
            radial_cache,
        )
    }

    fn can_reuse_phi_comp_for_atomic_start(
        &self,
        cell: &Cell,
        atoms: &[Atom],
        species: &[MixedBasisSpecies<'_>],
        n_atom: usize,
        used_radial_cache: bool,
    ) -> bool {
        let Some(stored) = self.phi_comp_start_key.as_ref() else {
            return false;
        };
        if self.phi_comp.rows() != self.comp_momenta.len() || self.phi_comp.cols() != n_atom {
            return false;
        }
        let caller = PhiCompStartKey::from_inputs(
            cell,
            atoms,
            species,
            self.comp_momenta.len(),
            n_atom,
            used_radial_cache,
        );
        *stored == caller
    }

    #[allow(clippy::too_many_arguments)]
    fn build_atomic_start_basis_distributed_inner<K: Collective>(
        &self,
        comm: &K,
        cell: &Cell,
        basis_pw: &PlaneWaveBasis,
        atoms: &[Atom],
        species: &[MixedBasisSpecies<'_>],
        nbands: usize,
        allow_phi_comp_reuse: bool,
        radial_cache: Option<&MixedBasisRadialCache>,
    ) -> Result<(ComplexMatrix, bool), MixedBasisError> {
        let n = self.n_mixed();
        if basis_pw.vectors().len() != self.n_pw {
            return Err(MixedBasisError::Shape(format!(
                "build_atomic_start_basis basis_pw len {} != n_pw {}",
                basis_pw.vectors().len(),
                self.n_pw
            )));
        }
        if nbands == 0 || nbands > n {
            return Err(MixedBasisError::Shape(format!(
                "build_atomic_start_basis requested {nbands} bands for dim {n}"
            )));
        }

        let mut species_channels: HashMap<&str, Vec<RadialChannel<'_>>> = HashMap::new();
        for sp in species {
            let mut chans = Vec::new();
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
                let chi_hat: Vec<f64> = wfc.radial_times_r.iter().map(|&v| v * inv_norm).collect();
                chans.push(RadialChannel::Pswfc {
                    mesh,
                    l: wfc.l,
                    chi_hat,
                });
            }
            species_channels.insert(sp.label, chans);
        }

        let pw_momenta: Vec<[f64; 3]> = basis_pw.momenta().iter().map(|g| g.cartesian).collect();
        let pw_q2: Vec<f64> = basis_pw.momenta().iter().map(|g| g.norm_squared).collect();
        let (phi_pw, _) = assemble_atomic_matrix_distributed(
            comm,
            cell,
            &pw_momenta,
            &pw_q2,
            atoms,
            &species_channels,
            radial_cache,
        )?;
        let n_atom = phi_pw.cols();

        let mut basis: Option<ComplexMatrix> = None;
        let mut used_atomic = false;

        if n_atom > 0 {
            let mut u_raw = ComplexMatrix::zeros(n, n_atom)?;
            for j in 0..n_atom {
                u_raw.column_mut(j)[..self.n_pw].copy_from_slice(phi_pw.column(j));
            }
            if self.n_ao_kept > 0 && !self.comp_to_aug.is_empty() {
                let proj_ao = if allow_phi_comp_reuse
                    && self.can_reuse_phi_comp_for_atomic_start(
                        cell,
                        atoms,
                        species,
                        n_atom,
                        radial_cache.is_some(),
                    ) {
                    gemm(
                        &self.chi,
                        MatrixOp::Adjoint,
                        &self.phi_comp,
                        MatrixOp::Identity,
                    )?
                } else {
                    let comp_q2: Vec<f64> = self
                        .comp_momenta
                        .iter()
                        .map(|q| q[0] * q[0] + q[1] * q[1] + q[2] * q[2])
                        .collect();
                    let (phi_comp_start, _) = assemble_atomic_matrix_distributed(
                        comm,
                        cell,
                        &self.comp_momenta,
                        &comp_q2,
                        atoms,
                        &species_channels,
                        radial_cache,
                    )?;
                    gemm(
                        &self.chi,
                        MatrixOp::Adjoint,
                        &phi_comp_start,
                        MatrixOp::Identity,
                    )?
                };
                for j in 0..n_atom {
                    u_raw.column_mut(j)[self.n_pw..].copy_from_slice(proj_ao.column(j));
                }
            }

            let mut gram = gemm(&u_raw, MatrixOp::Adjoint, &u_raw, MatrixOp::Identity)?;
            symmetrize_hermitian(&mut gram)?;
            let (eigs, vecs) = hermitian_eigh(&gram)?;
            let max_eig = eigs.iter().copied().fold(0.0_f64, f64::max);
            let keep_floor = (1e-8 * max_eig).max(1e-10);
            let kept: Vec<usize> = eigs
                .iter()
                .enumerate()
                .filter_map(|(i, &lam)| (lam > keep_floor).then_some(i))
                .collect();
            if !kept.is_empty() {
                let mut x = ComplexMatrix::zeros(n_atom, kept.len())?;
                for (k, &orig) in kept.iter().enumerate() {
                    let inv_sqrt = 1.0 / eigs[orig].sqrt();
                    let src = vecs.column(orig);
                    let dst = x.column_mut(k);
                    for i in 0..n_atom {
                        dst[i] = src[i] * inv_sqrt;
                    }
                }
                basis = Some(gemm(&u_raw, MatrixOp::Identity, &x, MatrixOp::Identity)?);
                used_atomic = true;
            }
        }

        let cur_cols = basis.as_ref().map_or(0, ComplexMatrix::cols);
        if cur_cols < nbands {
            let need = nbands - cur_cols;
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| {
                let ka = if a < self.n_pw {
                    self.pw_kinetic_diag[a]
                } else {
                    self.chi_kinetic_diag[a - self.n_pw]
                };
                let kb = if b < self.n_pw {
                    self.pw_kinetic_diag[b]
                } else {
                    self.chi_kinetic_diag[b - self.n_pw]
                };
                ka.total_cmp(&kb).then(a.cmp(&b))
            });
            let mut candidates = Vec::new();
            let batch_size = (need * 2).min(n);
            for &idx in order.iter().take(batch_size) {
                candidates.push(idx);
            }
            let mut pad = ComplexMatrix::zeros(n, candidates.len())?;
            for (j, &idx) in candidates.iter().enumerate() {
                pad[(idx, j)] = Complex64::new(1.0, 0.0);
            }
            let mut extra = if let Some(existing) = &basis {
                orthonormalize_block_against(existing, &pad, need)?
            } else {
                let mut exact = ComplexMatrix::zeros(n, need)?;
                for j in 0..need {
                    exact[(order[j], j)] = Complex64::new(1.0, 0.0);
                }
                exact
            };
            // Fallback sweep if the first 2*need canonical vectors overlapped existing atomic states.
            if extra.cols() < need {
                let mut combined = match &basis {
                    Some(b) if extra.cols() > 0 => hcat_matrices(b, &extra)?,
                    Some(b) => b.clone(),
                    None => extra.clone(),
                };
                let mut rem = Vec::new();
                for &idx in order.iter().skip(batch_size) {
                    if combined.cols() >= nbands {
                        break;
                    }
                    let mut col = ComplexMatrix::zeros(n, 1)?;
                    col[(idx, 0)] = Complex64::new(1.0, 0.0);
                    let orth = orthonormalize_block_against(&combined, &col, 1)?;
                    if orth.cols() == 1 {
                        combined = hcat_matrices(&combined, &orth)?;
                        rem.push(orth);
                    }
                }
                let _ = rem;
                basis = Some(combined);
            } else {
                basis = Some(match basis {
                    Some(b) => hcat_matrices(&b, &extra)?,
                    None => {
                        if extra.cols() > need {
                            let mut trimmed = ComplexMatrix::zeros(n, need)?;
                            for j in 0..need {
                                trimmed.column_mut(j).copy_from_slice(extra.column(j));
                            }
                            extra = trimmed;
                        }
                        extra
                    }
                });
            }
        }

        let mat = basis.ok_or_else(|| {
            MixedBasisError::Shape(format!(
                "could not build {nbands} orthonormal starting vectors in dimension {n}"
            ))
        })?;
        if mat.cols() < nbands {
            return Err(MixedBasisError::Shape(format!(
                "built only {} starting vectors for requested {nbands} bands",
                mat.cols()
            )));
        }
        Ok((mat, used_atomic))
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

/// Output from BAANDI's reference complex Davidson (`ref_davidson_complex`) in the mixed basis.
#[derive(Debug)]
pub struct MixedBasisRefEigenSolve {
    pub eigenvalues: Vec<f64>,
    pub eigenvectors: ComplexMatrix,
    pub hx: ComplexMatrix,
    pub residuals: Vec<f64>,
    pub converged: Vec<bool>,
    pub iterations: usize,
    pub h_columns: usize,
    pub restarts: usize,
    pub record: Option<RefDavidsonRecord>,
}

fn nonlocal_diagonal(nl: &NonlocalOperator, n_pw: usize) -> Vec<f64> {
    let mut diag = vec![0.0_f64; n_pw];
    for atom in nl.atoms() {
        let nc = atom.channel_count();
        if nc == 0 {
            continue;
        }
        let cols = atom.columns();
        let d = atom.coupling_hartree();
        for i in 0..nc {
            let bi = cols.column(i);
            let dii = d[i * nc + i];
            if dii != 0.0 {
                for g in 0..n_pw {
                    diag[g] += dii * bi[g].norm_sqr();
                }
            }
            for j in (i + 1)..nc {
                let dij = d[i * nc + j];
                if dij != 0.0 {
                    let bj = cols.column(j);
                    let two_d = 2.0 * dij;
                    for g in 0..n_pw {
                        diag[g] += two_d * (bi[g].re * bj[g].re + bi[g].im * bj[g].im);
                    }
                }
            }
        }
    }
    diag
}

struct SmoothPwOperator {
    ham_pw: Hamiltonian,
    transfer: Option<GridTransfer>,
    fft_aug: FftPlan3d,
    fft_smooth: FftPlan3d,
    dense_real_c: Array3<Complex64>,
    dense_rec: Array3<Complex64>,
    smooth_rec: Array3<Complex64>,
    smooth_real_c: Array3<Complex64>,
    pw_nonlocal_diag: Vec<f64>,
}

/// Maximum memory budget (bytes) for caching real-space complement functions $\Psi_\chi(r)$.
/// At Gamma, $\Psi_\chi(r)$ is stored as real `f64` (half the memory: 226 MB for C8, 995 MB for paddle).
pub(crate) const PSI_CHI_REAL_CACHE_BUDGET_BYTES: usize = 1024 * 1024 * 1024;
/// L2/L3-cache-friendly real-space strip length for tiled Parseval `H_AO,AO` GEMMs.
pub(crate) const AO_PARSEVAL_TILE: usize = 8192;

pub(crate) struct AoRealTileScratch {
    pub(crate) a_tile: RealMatrix,
    pub(crate) va_tile: RealMatrix,
    pub(crate) partial: RealMatrix,
    pub(crate) ws: RealGemmWorkspace,
}

struct AoFftWorker {
    fft: FftPlan3d,
    in_arr: Array3<Complex64>,
    rec_arr: Array3<Complex64>,
    real_tile: Option<AoRealTileScratch>,
}

enum AoRealValues {
    /// Gamma-exact real storage (`n_grid × n_ao`, half memory, real `dgemm` + real-pair packed FFT).
    Real {
        psi: RealMatrix,
        /// Exact negation FFT index `(-G mod dims)` for each PW mode, present when the PW
        /// sphere is inversion-symmetric (every Gamma sphere), enabling 2-columns-per-FFT packing.
        pw_neg_fft_indices: Option<Vec<[usize; 3]>>,
    },
    /// General complex storage (`n_grid × n_ao`) for non-Gamma Bloch k-points.
    Complex(ComplexMatrix),
}

/// Run a fallible range kernel across up to `n_workers` chunks in deterministic worker order,
/// parallelizing on `pool` when `pool` is present and more than one worker has work.
pub(crate) fn parallel_chunk_collect<T, F>(
    pool: Option<&Arc<WorkerPool>>,
    n_workers: usize,
    n_items: usize,
    f: F,
) -> Result<Vec<T>, MixedBasisError>
where
    T: Send,
    F: Fn(usize, usize, usize) -> Result<T, MixedBasisError> + Sync,
{
    if n_items == 0 {
        return Ok(Vec::new());
    }
    let active = n_workers.min(n_items).max(1);
    if active == 1 || pool.is_none() {
        return Ok(vec![f(0, 0, n_items)?]);
    }
    let pool = pool.expect("checked Some");
    let chunk = n_items.div_ceil(active);
    let slots: Vec<std::sync::Mutex<Option<Result<T, MixedBasisError>>>> =
        (0..active).map(|_| std::sync::Mutex::new(None)).collect();
    pool.install(|| {
        fn recurse<T, F>(
            first: usize,
            last: usize,
            chunk: usize,
            n_items: usize,
            slots: &[std::sync::Mutex<Option<Result<T, MixedBasisError>>>],
            f: &F,
        ) where
            T: Send,
            F: Fn(usize, usize, usize) -> Result<T, MixedBasisError> + Sync,
        {
            if last - first == 1 {
                let start = first * chunk;
                let end = (start + chunk).min(n_items);
                *slots[first].lock().expect("lock") = Some(f(first, start, end));
            } else {
                let mid = first + (last - first) / 2;
                WorkerPool::join(
                    || recurse(first, mid, chunk, n_items, slots, f),
                    || recurse(mid, last, chunk, n_items, slots, f),
                );
            }
        }
        recurse(0, active, chunk, n_items, &slots, &f);
    });
    let mut out = Vec::with_capacity(active);
    for slot in slots {
        out.push(slot.into_inner().expect("unlock").expect("filled")?);
    }
    Ok(out)
}

struct AoRealSpaceCache {
    values: AoRealValues,
    pw_pattern: SpherePattern,
    pw_aug_fft_indices: Vec<[usize; 3]>,
    workers: Vec<std::sync::Mutex<AoFftWorker>>,
}

struct AoBlockCache {
    /// Immutable lifted AO complement basis $\Psi_\chi = Q [0; I_{N_{\mathrm{AO}}}]$ (`n_aug × n_ao_kept`).
    psi_chi: ComplexMatrix,
    /// Constant potential-independent coupling $H_{0,\mathrm{PW,AO}} = P_{\mathrm{PW}}(V_{\mathrm{nl,aug}} \Psi_\chi)$.
    h0_pw_ao: ComplexMatrix,
    /// Constant potential-independent AO block $H_{0,\mathrm{AO,AO}} = \chi^\dagger (T_{\mathrm{comp}} + V_{\mathrm{nl,aug}}) \Psi_\chi$.
    h0_ao_ao: ComplexMatrix,
    /// Exact coupling block $H_{\mathrm{PW,AO}} = P_{\mathrm{PW}} (H_{\mathrm{aug}} \Psi_\chi)$ (`n_pw × n_ao_kept`).
    h_pw_ao: ComplexMatrix,
    /// Exact Hermitian AO block $H_{\mathrm{AO,AO}} = \Psi_\chi^\dagger H_{\mathrm{aug}} \Psi_\chi$ (`n_ao_kept × n_ao_kept`).
    h_ao_ao: ComplexMatrix,
    /// Persistent-plan, cache-tiled real-space AO complement accelerator (zero backward FFTs,
    /// zero nonlocal applies, real-pair packed pruned forward FFTs at Gamma).
    real_cache: Option<AoRealSpaceCache>,
}

/// Serial collective used by `ref_davidson_complex` for intra-k mixed-basis solves
/// (MPI distribution occurs across k-points in the engine driver).
#[derive(Clone, Copy, Default)]
struct SerialLocal;
impl Collective for SerialLocal {
    fn rank(&self) -> usize {
        0
    }
    fn size(&self) -> usize {
        1
    }
    fn barrier(&self) -> Result<(), MpiError> {
        Ok(())
    }
    fn allgatherv_f64(
        &self,
        local: &[f64],
        counts: &[usize],
        out: &mut [f64],
    ) -> Result<(), MpiError> {
        if counts != [local.len()] || out.len() != local.len() {
            return Err(MpiError::Shape("serial mixed_basis gather"));
        }
        out.copy_from_slice(local);
        Ok(())
    }
    fn tree_sum_f64(&self, local: &[f64], out: &mut [f64]) -> Result<(), MpiError> {
        self.allgatherv_f64(local, &[local.len()], out)
    }
    fn bcast_f64(&self, _: &mut [f64], root: usize) -> Result<(), MpiError> {
        if root == 0 {
            Ok(())
        } else {
            Err(MpiError::Shape("serial mixed_basis root"))
        }
    }
    fn alltoall_f64(&self, send: &[f64], block: usize, recv: &mut [f64]) -> Result<(), MpiError> {
        self.allgatherv_f64(send, &[block], recv)
    }
}

struct MixedBasisOpAdapter<'a> {
    ham: &'a MixedBasisHamiltonian,
    rows: Vec<usize>,
    pool: Option<Arc<WorkerPool>>,
}

impl DistributedComplexOperator for MixedBasisOpAdapter<'_> {
    fn global_len(&self) -> usize {
        self.ham.space.n_mixed()
    }
    fn local_rows(&self) -> &[usize] {
        &self.rows
    }
    fn worker_pool(&self) -> Option<Arc<WorkerPool>> {
        self.pool.clone()
    }
    fn apply_block<K: Collective>(
        &mut self,
        _comm: &K,
        x: &ComplexMatrix,
        out: &mut ComplexMatrix,
    ) -> Result<(), SolverError> {
        self.ham
            .apply_block_into(x, out)
            .map_err(|e| SolverError::Application(e.to_string()))
    }
}

/// Optional on-site Hubbard operator $V_U = P_{\mathrm{mixed}} V P_{\mathrm{mixed}}^\dagger$
/// acting directly in the orthonormal mixed basis ($P_{\mathrm{mixed}} = Q^\dagger \tilde{\Phi}_{\mathrm{aug}}$).
pub(crate) struct HubbardMixedTerm {
    proj: ComplexMatrix,
    dims: Vec<usize>,
    offsets: Vec<usize>,
    coupling: Vec<Complex64>,
}

impl HubbardMixedTerm {
    pub(crate) fn new(proj: ComplexMatrix, site_dims: &[usize]) -> Result<Self, MixedBasisError> {
        let count: usize = site_dims.iter().sum();
        if proj.cols() != count {
            return Err(MixedBasisError::Shape(format!(
                "hubbard projector columns {} != sum of site dims {count}",
                proj.cols()
            )));
        }
        let mut offsets = Vec::with_capacity(site_dims.len());
        let mut off = 0usize;
        for &d in site_dims {
            offsets.push(off);
            off += d;
        }
        let coupling_len: usize = site_dims.iter().map(|d| d * d).sum();
        Ok(Self {
            proj,
            dims: site_dims.to_vec(),
            offsets,
            coupling: vec![Complex64::default(); coupling_len],
        })
    }

    pub(crate) fn set_coupling(
        &mut self,
        v: &crate::hubbard::Occupations,
        spin: usize,
    ) -> Result<(), MixedBasisError> {
        if v.dims() != self.dims.as_slice() || spin >= v.spins() {
            return Err(MixedBasisError::Shape(
                "hubbard coupling shape mismatch".into(),
            ));
        }
        let mut at = 0usize;
        for site in 0..self.dims.len() {
            let block = v.block(spin, site);
            self.coupling[at..at + block.len()].copy_from_slice(block);
            at += block.len();
        }
        Ok(())
    }

    fn couple_column(&self, p: &[Complex64], q: &mut [Complex64]) {
        let mut at = 0usize;
        for (&d, &o) in self.dims.iter().zip(&self.offsets) {
            let v = &self.coupling[at..at + d * d];
            for m in 0..d {
                let mut sum = Complex64::default();
                for mp in 0..d {
                    sum += v[m * d + mp] * p[o + mp];
                }
                q[o + m] = sum;
            }
            at += d * d;
        }
    }

    pub(crate) fn add_diagonal(&self, diag: &mut [f64]) {
        let rows = self.proj.rows();
        debug_assert_eq!(rows, diag.len());
        for (i, slot) in diag.iter_mut().enumerate().take(rows) {
            let mut at = 0usize;
            let mut add = 0.0_f64;
            for (&d, &o) in self.dims.iter().zip(&self.offsets) {
                let v = &self.coupling[at..at + d * d];
                for m in 0..d {
                    let p_im = self.proj[(i, o + m)];
                    for mp in 0..d {
                        add += (p_im * v[m * d + mp] * self.proj[(i, o + mp)].conj()).re;
                    }
                }
                at += d * d;
            }
            *slot += add;
        }
    }

    pub(crate) fn apply_add(
        &self,
        x: &ComplexMatrix,
        out: &mut ComplexMatrix,
    ) -> Result<(), MixedBasisError> {
        let n_hub = self.proj.cols();
        let nb = x.cols();
        if n_hub == 0 || nb == 0 || self.proj.rows() == 0 {
            return Ok(());
        }
        let p = gemm(&self.proj, MatrixOp::Adjoint, x, MatrixOp::Identity)?;
        let mut q = ComplexMatrix::zeros(n_hub, nb)?;
        for b in 0..nb {
            self.couple_column(p.column(b), q.column_mut(b));
        }
        let delta = gemm(&self.proj, MatrixOp::Identity, &q, MatrixOp::Identity)?;
        for (dst, &val) in out.as_mut_slice().iter_mut().zip(delta.as_slice()) {
            *dst += val;
        }
        Ok(())
    }

    pub(crate) fn apply_add_distributed<K: Collective>(
        &self,
        comm: &K,
        x: &ComplexMatrix,
        out: &mut ComplexMatrix,
    ) -> Result<(), SolverError> {
        let n_hub = self.proj.cols();
        let nb = x.cols();
        if n_hub == 0 || nb == 0 {
            return Ok(());
        }
        let local_p = if self.proj.rows() > 0 {
            gemm(&self.proj, MatrixOp::Adjoint, x, MatrixOp::Identity)?
        } else {
            ComplexMatrix::zeros(n_hub, nb)?
        };
        let send_f: Vec<f64> = local_p
            .as_slice()
            .iter()
            .flat_map(|z| [z.re, z.im])
            .collect();
        let mut recv_f = vec![0.0_f64; send_f.len()];
        comm.tree_sum_f64(&send_f, &mut recv_f)
            .map_err(|e| SolverError::Application(format!("mixed_basis hubbard tree_sum: {e}")))?;
        let global_data: Vec<Complex64> = recv_f
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| Complex64::new(pair[0], pair[1]))
            .collect();
        let global_p = ComplexMatrix::new(n_hub, nb, global_data)?;
        let mut q = ComplexMatrix::zeros(n_hub, nb)?;
        for b in 0..nb {
            self.couple_column(global_p.column(b), q.column_mut(b));
        }
        if self.proj.rows() > 0 {
            let delta = gemm(&self.proj, MatrixOp::Identity, &q, MatrixOp::Identity)?;
            for (dst, &val) in out.as_mut_slice().iter_mut().zip(delta.as_slice()) {
                *dst += val;
            }
        }
        Ok(())
    }
}

/// Orthonormal mixed-basis Hamiltonian $H_{\mathrm{mixed}} = Q^\dagger H_{\mathrm{aug}} Q$,
/// wrapping BAANDI's exact augmentation-sphere `Hamiltonian` with optional exact
/// block decomposition ($H_{\mathrm{PW,PW}}$ on the smooth `4 * ecut_pw` grid and
/// per-SCF cached $H_{\mathrm{PW,AO}}, H_{\mathrm{AO,AO}}$).
pub struct MixedBasisHamiltonian {
    ham_aug: Hamiltonian,
    space: MixedBasisSpace,
    dense_solver_max_dim: usize,
    pw_op: Option<SmoothPwOperator>,
    ao_cache: Option<AoBlockCache>,
    hubbard: Option<HubbardMixedTerm>,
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
            pw_op: None,
            ao_cache: None,
            hubbard: None,
        })
    }

    /// Construct an exact block-decomposed mixed-basis Hamiltonian $H_{\mathrm{mixed}} = Q^\dagger H_{\mathrm{aug}} Q$.
    ///
    /// - $H_{\mathrm{PW,PW}}$ is evaluated on `ham_pw` (smooth `4 * ecut_pw` FFT grid + `N_PW`-row nonlocal).
    /// - $H_{\mathrm{PW,AO}}$ and $H_{\mathrm{AO,AO}}$ are precomputed once per `set_local_potential`
    ///   by applying `ham_aug` once to the `n_ao_kept` lifted complement basis columns $\Psi_\chi$.
    ///
    /// Mathematically identical to `Q^\dagger H_aug Q` to machine precision (~1e-14 Ha) whenever
    /// `density_basis_smooth` covers every difference $G_1 - G_2$ of `basis_pw` alias-free on `ham_pw`'s grid.
    pub fn new_block_decomposed(
        ham_aug: Hamiltonian,
        ham_pw: Hamiltonian,
        density_basis_smooth: &PlaneWaveBasis,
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
        if ham_pw.dimension() != space.n_pw() {
            return Err(MixedBasisError::Shape(format!(
                "PW Hamiltonian dimension {} != space.n_pw() {}",
                ham_pw.dimension(),
                space.n_pw()
            )));
        }
        // Verify exact 1-to-1 Miller ordering between ham_pw and ham_aug[pw_to_aug].
        let pw_mom = ham_pw.basis_momenta();
        let aug_mom = ham_aug.basis_momenta();
        let mut min_m = [i32::MAX; 3];
        let mut max_m = [i32::MIN; 3];
        for (ipw, &iaug) in space.pw_to_aug().iter().enumerate() {
            if pw_mom[ipw].miller != aug_mom[iaug].miller {
                return Err(MixedBasisError::BasisNotNested(format!(
                    "ham_pw vector {ipw} miller {:?} != ham_aug[{iaug}] miller {:?}",
                    pw_mom[ipw].miller, aug_mom[iaug].miller
                )));
            }
            for a in 0..3 {
                min_m[a] = min_m[a].min(pw_mom[ipw].miller[a]);
                max_m[a] = max_m[a].max(pw_mom[ipw].miller[a]);
            }
        }

        let aug_dims = ham_aug.fft_grid().dims();
        let smooth_dims = ham_pw.fft_grid().dims();
        let transfer = if smooth_dims == aug_dims {
            None
        } else {
            // Algebraic zero-aliasing proof: every G1 - G2 in PW sphere has span <= max_m - min_m;
            // requiring 2*(max_m - min_m) + 1 <= smooth_dims guarantees zero convolution wrap-around.
            if !pw_mom.is_empty() {
                for a in 0..3 {
                    let span = (i64::from(max_m[a]) - i64::from(min_m[a])) as usize;
                    if 2 * span + 1 > smooth_dims[a] {
                        return Err(MixedBasisError::Shape(format!(
                            "smooth FFT grid {:?} too small for alias-free PW convolution on axis {a} (need >= {})",
                            smooth_dims,
                            2 * span + 1
                        )));
                    }
                }
            }
            Some(GridTransfer::new(
                density_basis_smooth,
                smooth_dims,
                aug_dims,
            )?)
        };

        let pw_nonlocal_diag = nonlocal_diagonal(ham_pw.nonlocal(), space.n_pw());
        let pw_op = SmoothPwOperator {
            ham_pw,
            transfer,
            fft_aug: FftPlan3d::new(aug_dims)?,
            fft_smooth: FftPlan3d::new(smooth_dims)?,
            dense_real_c: Array3::zeros(aug_dims),
            dense_rec: Array3::zeros(aug_dims),
            smooth_rec: Array3::zeros(smooth_dims),
            smooth_real_c: Array3::zeros(smooth_dims),
            pw_nonlocal_diag,
        };

        let ao_cache = if space.n_ao_kept() > 0 {
            let n_ao = space.n_ao_kept();
            let n_aug = space.n_aug();
            let n_pw = space.n_pw();
            let n_comp = space.n_comp();
            let mut psi_chi = ComplexMatrix::zeros(n_aug, n_ao)?;
            for a in 0..n_ao {
                let src = space.chi().column(a);
                let dst = psi_chi.column_mut(a);
                for (ic, &iaug) in space.comp_to_aug().iter().enumerate() {
                    dst[iaug] = src[ic];
                }
            }

            // Precompute constant (potential-independent) (T + V_nl_aug) * psi_chi ONCE at setup.
            let nl_aug = ham_aug.nonlocal();
            let aug_kin = ham_aug.kinetic_diagonal();
            let mut h0_pw_ao = ComplexMatrix::zeros(n_pw, n_ao)?;
            let mut h0_comp = ComplexMatrix::zeros(n_comp, n_ao)?;
            let mut nl_out = vec![Complex64::default(); n_aug];
            let mut nl_scratch = vec![Complex64::default(); nl_aug.scratch_len()];
            for a in 0..n_ao {
                nl_out.fill(Complex64::default());
                nl_aug.apply_into(psi_chi.column(a), &mut nl_out, &mut nl_scratch)?;
                let dst_pw = h0_pw_ao.column_mut(a);
                for (ipw, &iaug) in space.pw_to_aug().iter().enumerate() {
                    dst_pw[ipw] = nl_out[iaug];
                }
                let src_chi = space.chi().column(a);
                let dst_comp = h0_comp.column_mut(a);
                for (ic, &iaug) in space.comp_to_aug().iter().enumerate() {
                    dst_comp[ic] = nl_out[iaug] + aug_kin[iaug] * src_chi[ic];
                }
            }
            let mut h0_ao_ao = gemm(space.chi(), MatrixOp::Adjoint, &h0_comp, MatrixOp::Identity)?;
            symmetrize_hermitian(&mut h0_ao_ao)?;

            // Build persistent real-space AO complement cache when within budget.
            // At Gamma, Psi_chi(r) is purely real (half memory, 2-columns-per-FFT real-pair
            // packing, and cache-tiled real dgemm).
            let n_grid = aug_dims[0] * aug_dims[1] * aug_dims[2];
            let is_gamma = space.k_fractional().iter().all(|&k| k.abs() <= 1e-13);
            let bytes_per_elem = if is_gamma {
                std::mem::size_of::<f64>()
            } else {
                std::mem::size_of::<Complex64>()
            };
            let est_bytes = n_grid.saturating_mul(n_ao).saturating_mul(bytes_per_elem);
            let real_cache = if est_bytes <= PSI_CHI_REAL_CACHE_BUDGET_BYTES {
                let aug_g_to_fft = ham_aug.fft_grid().g_to_fft();
                let pw_aug_fft_indices: Vec<[usize; 3]> = space
                    .pw_to_aug()
                    .iter()
                    .map(|&iaug| aug_g_to_fft[iaug])
                    .collect();
                let comp_aug_fft_indices: Vec<[usize; 3]> = space
                    .comp_to_aug()
                    .iter()
                    .map(|&iaug| aug_g_to_fft[iaug])
                    .collect();
                let pw_pattern = SpherePattern::from_indices(aug_dims, &pw_aug_fft_indices)?;
                let comp_pattern = SpherePattern::from_indices(aug_dims, &comp_aug_fft_indices)?;

                let n_workers = ham_aug.inner_threads().min(n_ao).max(1);
                let mut workers = Vec::with_capacity(n_workers);
                for _ in 0..n_workers {
                    workers.push(std::sync::Mutex::new(AoFftWorker {
                        fft: FftPlan3d::new(aug_dims)?,
                        in_arr: Array3::zeros(aug_dims),
                        rec_arr: Array3::zeros(aug_dims),
                        real_tile: None,
                    }));
                }

                // Compute Psi_chi(r) columns (in parallel on WorkerPool when n_workers > 1).
                let mut cols_complex: Vec<Vec<Complex64>> = vec![Vec::new(); n_ao];
                let compute_col =
                    |w: &mut AoFftWorker,
                     a: usize|
                     -> Result<(Vec<Complex64>, f64), MixedBasisError> {
                        w.rec_arr.fill(Complex64::default());
                        let chi_col = space.chi().column(a);
                        for (&idx, &val) in comp_aug_fft_indices.iter().zip(chi_col) {
                            w.rec_arr[idx] = val;
                        }
                        w.fft
                            .to_real_pruned(&w.rec_arr, &comp_pattern, &mut w.in_arr)?;
                        let slice = w.in_arr.as_slice().expect("contiguous");
                        let max_im = slice.iter().map(|z| z.im.abs()).fold(0.0_f64, f64::max);
                        Ok((slice.to_vec(), max_im))
                    };
                let mut max_im_all = 0.0_f64;
                let chunks = parallel_chunk_collect(
                    ham_aug.worker_pool().as_ref(),
                    n_workers,
                    n_ao,
                    |w_idx, s, e| {
                        let mut w = workers[w_idx].lock().expect("lock");
                        let mut out = Vec::with_capacity(e.saturating_sub(s));
                        for a in s..e {
                            let (vec, im) = compute_col(&mut w, a)?;
                            out.push((a, vec, im));
                        }
                        Ok(out)
                    },
                )?;
                for list in chunks {
                    for (a, vec, im) in list {
                        max_im_all = max_im_all.max(im);
                        cols_complex[a] = vec;
                    }
                }

                // Dynamic fail-closed realness check (zero assumption on symmetry or k-point).
                let values = if max_im_all < 1e-12 {
                    let mut psi = RealMatrix::zeros(n_grid, n_ao)?;
                    for (a, col) in cols_complex.iter().enumerate() {
                        let dst = &mut psi.as_mut_slice()[a * n_grid..(a + 1) * n_grid];
                        for (d, z) in dst.iter_mut().zip(col) {
                            *d = z.re;
                        }
                    }
                    // Verify PW sphere inversion symmetry for exact 2-columns-per-FFT real-pair packing.
                    let pw_set: std::collections::HashSet<[usize; 3]> =
                        pw_aug_fft_indices.iter().copied().collect();
                    let mut neg_indices = Vec::with_capacity(n_pw);
                    let mut inv_ok = true;
                    for &[i, j, k] in &pw_aug_fft_indices {
                        let neg = [
                            if i == 0 { 0 } else { aug_dims[0] - i },
                            if j == 0 { 0 } else { aug_dims[1] - j },
                            if k == 0 { 0 } else { aug_dims[2] - k },
                        ];
                        if !pw_set.contains(&neg) {
                            inv_ok = false;
                            break;
                        }
                        neg_indices.push(neg);
                    }
                    AoRealValues::Real {
                        psi,
                        pw_neg_fft_indices: inv_ok.then_some(neg_indices),
                    }
                } else if n_grid
                    .saturating_mul(n_ao)
                    .saturating_mul(std::mem::size_of::<Complex64>())
                    <= PSI_CHI_REAL_CACHE_BUDGET_BYTES
                {
                    let mut psi = ComplexMatrix::zeros(n_grid, n_ao)?;
                    for (a, col) in cols_complex.into_iter().enumerate() {
                        psi.column_mut(a).copy_from_slice(&col);
                    }
                    AoRealValues::Complex(psi)
                } else {
                    // Complex storage exceeded budget; skip real_cache.
                    AoRealValues::Complex(ComplexMatrix::zeros(0, 0)?)
                };

                let keep_cache = match &values {
                    AoRealValues::Real { .. } => {
                        let max_len = AO_PARSEVAL_TILE.min(n_grid);
                        let serial_pool = WorkerPool::new(1).map_err(|_| HamiltonianError::Busy)?;
                        for w_mutex in &workers {
                            let mut w = w_mutex.lock().expect("lock");
                            w.real_tile = Some(AoRealTileScratch {
                                a_tile: RealMatrix::zeros(max_len, n_ao)?,
                                va_tile: RealMatrix::zeros(max_len, n_ao)?,
                                partial: RealMatrix::zeros(n_ao, n_ao)?,
                                ws: RealGemmWorkspace::with_pool(
                                    max_len,
                                    n_ao,
                                    Arc::clone(&serial_pool),
                                )?,
                            });
                        }
                        true
                    }
                    AoRealValues::Complex(m) => m.rows() == n_grid,
                };
                keep_cache.then_some(AoRealSpaceCache {
                    values,
                    pw_pattern,
                    pw_aug_fft_indices,
                    workers,
                })
            } else {
                None
            };

            Some(AoBlockCache {
                psi_chi,
                h0_pw_ao,
                h0_ao_ao,
                h_pw_ao: ComplexMatrix::zeros(n_pw, n_ao)?,
                h_ao_ao: ComplexMatrix::zeros(n_ao, n_ao)?,
                real_cache,
            })
        } else {
            None
        };

        let mut this = Self {
            ham_aug,
            space,
            dense_solver_max_dim,
            pw_op: Some(pw_op),
            ao_cache,
            hubbard: None,
        };
        this.refresh_blocks()?;
        Ok(this)
    }

    pub fn is_block_decomposed(&self) -> bool {
        self.pw_op.is_some()
    }

    pub fn uses_dense_solver(&self) -> bool {
        self.space.n_mixed() <= self.dense_solver_max_dim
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
        self.refresh_blocks()
    }

    /// Attach on-site Hubbard projector columns $P_{\mathrm{mixed}} = Q^\dagger \tilde{\Phi}_{\mathrm{aug}}$
    /// (`n_mixed × n_hub`). When not attached, the Hamiltonian path is untouched.
    pub fn set_hubbard_projectors(
        &mut self,
        proj_mixed: ComplexMatrix,
        site_dims: &[usize],
    ) -> Result<(), MixedBasisError> {
        if proj_mixed.rows() != self.space.n_mixed() {
            return Err(MixedBasisError::Shape(format!(
                "hubbard projector rows {} != n_mixed {}",
                proj_mixed.rows(),
                self.space.n_mixed()
            )));
        }
        self.hubbard = Some(HubbardMixedTerm::new(proj_mixed, site_dims)?);
        Ok(())
    }

    /// Update the Hubbard coupling blocks $V(n_{\mathrm{in}})$ for `spin`.
    pub fn set_hubbard_coupling(
        &mut self,
        v: &crate::hubbard::Occupations,
        spin: usize,
    ) -> Result<(), MixedBasisError> {
        let Some(hub) = self.hubbard.as_mut() else {
            return Err(MixedBasisError::InvalidConfig(
                "set_hubbard_coupling called without attached hubbard projectors".into(),
            ));
        };
        hub.set_coupling(v, spin)
    }

    /// Detach any Hubbard term (restoring the bit-identical non-Hubbard path).
    pub fn clear_hubbard(&mut self) {
        self.hubbard = None;
    }

    /// Refresh the smooth PW local potential and the exact cached AO blocks
    /// ($H_{\mathrm{PW,AO}}, H_{\mathrm{AO,AO}}$) from `ham_aug`'s current local potential.
    pub fn refresh_blocks(&mut self) -> Result<(), MixedBasisError> {
        if let Some(pw) = &mut self.pw_op {
            let aug_vals = self.ham_aug.local_potential_values();
            if let Some(transfer) = &pw.transfer {
                for (dst, &v) in pw.dense_real_c.iter_mut().zip(aug_vals) {
                    *dst = Complex64::new(v, 0.0);
                }
                pw.fft_aug
                    .to_reciprocal(&pw.dense_real_c, &mut pw.dense_rec)?;
                let dense_slice = pw
                    .dense_rec
                    .as_slice()
                    .ok_or_else(|| MixedBasisError::Shape("non-contiguous dense_rec".into()))?;
                let smooth_slice = pw
                    .smooth_rec
                    .as_slice_mut()
                    .ok_or_else(|| MixedBasisError::Shape("non-contiguous smooth_rec".into()))?;
                transfer.restrict(dense_slice, smooth_slice)?;
                pw.fft_smooth
                    .to_real(&pw.smooth_rec, &mut pw.smooth_real_c)?;
                let v_smooth = pw.smooth_real_c.mapv(|z| z.re);
                pw.ham_pw.set_local_potential(v_smooth)?;
            } else {
                let dims = pw.ham_pw.fft_grid().dims();
                let v_copy = Array3::from_shape_vec(dims, aug_vals.to_vec())
                    .map_err(|e| MixedBasisError::Shape(e.to_string()))?;
                pw.ham_pw.set_local_potential(v_copy)?;
            }
        }

        if let Some(cache) = &mut self.ao_cache {
            let n_ao = cache.psi_chi.cols();
            let n_pw = self.space.n_pw();
            if let Some(rc) = &cache.real_cache {
                let v_vals = self.ham_aug.local_potential_values();
                let n_grid = v_vals.len();
                let inv_n = 1.0 / n_grid as f64;
                let pool_opt = self.ham_aug.worker_pool();
                let n_workers = rc.workers.len().max(1);

                match &rc.values {
                    AoRealValues::Real {
                        psi,
                        pw_neg_fft_indices,
                    } => {
                        // 1) Exact H_AO,AO via L2-cache-tiled real dgemm (ZERO per-SCF allocation or thread spawn, 4x fewer flops!).
                        let psi_slice = psi.as_slice();
                        let n_tiles = n_grid.div_ceil(AO_PARSEVAL_TILE);
                        let compute_real_tile_range =
                            |w_idx: usize,
                             t_start: usize,
                             t_end: usize|
                             -> Result<Vec<f64>, MixedBasisError> {
                                let mut acc = vec![0.0_f64; n_ao * n_ao];
                                if t_start >= t_end {
                                    return Ok(acc);
                                }
                                let mut w = rc.workers[w_idx].lock().expect("lock");
                                let tile = w
                                    .real_tile
                                    .as_mut()
                                    .expect("real_tile initialized for Real cache");
                                for t in t_start..t_end {
                                    let r0 = t * AO_PARSEVAL_TILE;
                                    let r1 = (r0 + AO_PARSEVAL_TILE).min(n_grid);
                                    let len = r1 - r0;
                                    tile.a_tile.reshape_within_storage(len, n_ao)?;
                                    tile.va_tile.reshape_within_storage(len, n_ao)?;
                                    for col in 0..n_ao {
                                        let src = &psi_slice[col * n_grid + r0..col * n_grid + r1];
                                        let dst_a = &mut tile.a_tile.as_mut_slice()
                                            [col * len..(col + 1) * len];
                                        let dst_va = &mut tile.va_tile.as_mut_slice()
                                            [col * len..(col + 1) * len];
                                        dst_a.copy_from_slice(src);
                                        for i in 0..len {
                                            dst_va[i] = src[i] * v_vals[r0 + i];
                                        }
                                    }
                                    tile.ws.multiply_into(
                                        tile.a_tile.as_ref(),
                                        RealOp::Transpose,
                                        tile.va_tile.as_ref(),
                                        tile.partial.as_mut(),
                                    )?;
                                    for (dst, &p) in acc.iter_mut().zip(tile.partial.as_slice()) {
                                        *dst += p;
                                    }
                                }
                                Ok(acc)
                            };

                        let mut v_ao_real = vec![0.0_f64; n_ao * n_ao];
                        for part in parallel_chunk_collect(
                            pool_opt.as_ref(),
                            n_workers,
                            n_tiles,
                            compute_real_tile_range,
                        )? {
                            for (dst, &val) in v_ao_real.iter_mut().zip(&part) {
                                *dst += val;
                            }
                        }
                        for (dst, (&vr, &h0)) in cache
                            .h_ao_ao
                            .as_mut_slice()
                            .iter_mut()
                            .zip(v_ao_real.iter().zip(cache.h0_ao_ao.as_slice()))
                        {
                            *dst = Complex64::new(vr * inv_n, 0.0) + h0;
                        }
                        symmetrize_hermitian(&mut cache.h_ao_ao)?;

                        // 2) Exact H_PW,AO via persistent-plan pruned forward FFT with exact 2-column
                        // real-pair packing (halves FFT count at Gamma: 32 -> 16, 72 -> 36!).
                        let pw_pattern = &rc.pw_pattern;
                        let pw_indices = &rc.pw_aug_fft_indices;
                        let h0_pw_ref = &cache.h0_pw_ao;
                        let n_tasks = if pw_neg_fft_indices.is_some() {
                            n_ao.div_ceil(2)
                        } else {
                            n_ao
                        };
                        let run_fft_chunk = |w_idx: usize,
                                             t_start: usize,
                                             t_end: usize|
                         -> Result<
                            Vec<(usize, Vec<Complex64>)>,
                            MixedBasisError,
                        > {
                            let mut out = Vec::with_capacity((t_end.saturating_sub(t_start)) * 2);
                            if t_start >= t_end {
                                return Ok(out);
                            }
                            let mut w = rc.workers[w_idx].lock().expect("lock");
                            if let Some(neg_indices) = pw_neg_fft_indices {
                                for pair_idx in t_start..t_end {
                                    let a0 = 2 * pair_idx;
                                    let a1 = a0 + 1;
                                    let c0 = &psi_slice[a0 * n_grid..(a0 + 1) * n_grid];
                                    let in_slice = w.in_arr.as_slice_mut().expect("contiguous");
                                    if a1 < n_ao {
                                        let c1 = &psi_slice[a1 * n_grid..(a1 + 1) * n_grid];
                                        for r in 0..n_grid {
                                            let vr = v_vals[r];
                                            in_slice[r] = Complex64::new(vr * c0[r], vr * c1[r]);
                                        }
                                    } else {
                                        for r in 0..n_grid {
                                            in_slice[r] = Complex64::new(v_vals[r] * c0[r], 0.0);
                                        }
                                    }
                                    let AoFftWorker {
                                        fft,
                                        in_arr,
                                        rec_arr,
                                        ..
                                    } = &mut *w;
                                    fft.to_reciprocal_pruned(in_arr, pw_pattern, rec_arr)?;
                                    let h0_0 = h0_pw_ref.column(a0);
                                    if a1 < n_ao {
                                        let h0_1 = h0_pw_ref.column(a1);
                                        let mut dst0 = vec![Complex64::default(); n_pw];
                                        let mut dst1 = vec![Complex64::default(); n_pw];
                                        for ipw in 0..n_pw {
                                            let zp = rec_arr[pw_indices[ipw]];
                                            let zm = rec_arr[neg_indices[ipw]].conj();
                                            let f0 = Complex64::new(
                                                0.5 * (zp.re + zm.re),
                                                0.5 * (zp.im + zm.im),
                                            );
                                            let f1 = Complex64::new(
                                                0.5 * (zp.im - zm.im),
                                                0.5 * (zm.re - zp.re),
                                            );
                                            dst0[ipw] = f0 + h0_0[ipw];
                                            dst1[ipw] = f1 + h0_1[ipw];
                                        }
                                        out.push((a0, dst0));
                                        out.push((a1, dst1));
                                    } else {
                                        let mut dst0 = vec![Complex64::default(); n_pw];
                                        for (ipw, &idx) in pw_indices.iter().enumerate() {
                                            dst0[ipw] = rec_arr[idx] + h0_0[ipw];
                                        }
                                        out.push((a0, dst0));
                                    }
                                }
                            } else {
                                for a in t_start..t_end {
                                    let c = &psi_slice[a * n_grid..(a + 1) * n_grid];
                                    let in_slice = w.in_arr.as_slice_mut().expect("contiguous");
                                    for r in 0..n_grid {
                                        in_slice[r] = Complex64::new(v_vals[r] * c[r], 0.0);
                                    }
                                    let AoFftWorker {
                                        fft,
                                        in_arr,
                                        rec_arr,
                                        ..
                                    } = &mut *w;
                                    fft.to_reciprocal_pruned(in_arr, pw_pattern, rec_arr)?;
                                    let h0_col = h0_pw_ref.column(a);
                                    let mut dst = vec![Complex64::default(); n_pw];
                                    for (ipw, &idx) in pw_indices.iter().enumerate() {
                                        dst[ipw] = rec_arr[idx] + h0_col[ipw];
                                    }
                                    out.push((a, dst));
                                }
                            }
                            Ok(out)
                        };

                        for cols in parallel_chunk_collect(
                            pool_opt.as_ref(),
                            n_workers,
                            n_tasks,
                            run_fft_chunk,
                        )? {
                            for (a, col) in cols {
                                cache.h_pw_ao.column_mut(a).copy_from_slice(&col);
                            }
                        }
                    }
                    AoRealValues::Complex(psi) => {
                        // General complex k-point path: L2-tiled zgemm + persistent-plan pruned forward FFT.
                        let tile_len = 4096usize.min(n_grid);
                        let n_tiles = n_grid.div_ceil(tile_len);
                        let mut v_ao_acc = vec![Complex64::default(); n_ao * n_ao];
                        let mut full_a_tile = ComplexMatrix::zeros(tile_len, n_ao)?;
                        let mut full_va_tile = ComplexMatrix::zeros(tile_len, n_ao)?;
                        for t in 0..n_tiles {
                            let r0 = t * tile_len;
                            let r1 = (r0 + tile_len).min(n_grid);
                            let len = r1 - r0;
                            let partial = if len == tile_len {
                                for col in 0..n_ao {
                                    let src = &psi.column(col)[r0..r1];
                                    full_a_tile.column_mut(col).copy_from_slice(src);
                                    let dst = full_va_tile.column_mut(col);
                                    for i in 0..len {
                                        dst[i] = src[i] * v_vals[r0 + i];
                                    }
                                }
                                gemm(
                                    &full_a_tile,
                                    MatrixOp::Adjoint,
                                    &full_va_tile,
                                    MatrixOp::Identity,
                                )?
                            } else {
                                let mut a_tile = ComplexMatrix::zeros(len, n_ao)?;
                                let mut va_tile = ComplexMatrix::zeros(len, n_ao)?;
                                for col in 0..n_ao {
                                    let src = &psi.column(col)[r0..r1];
                                    a_tile.column_mut(col).copy_from_slice(src);
                                    let dst = va_tile.column_mut(col);
                                    for i in 0..len {
                                        dst[i] = src[i] * v_vals[r0 + i];
                                    }
                                }
                                gemm(&a_tile, MatrixOp::Adjoint, &va_tile, MatrixOp::Identity)?
                            };
                            for (dst, &p) in v_ao_acc.iter_mut().zip(partial.as_slice()) {
                                *dst += p;
                            }
                        }
                        for (dst, (&vc, &h0)) in cache
                            .h_ao_ao
                            .as_mut_slice()
                            .iter_mut()
                            .zip(v_ao_acc.iter().zip(cache.h0_ao_ao.as_slice()))
                        {
                            *dst = vc * inv_n + h0;
                        }
                        symmetrize_hermitian(&mut cache.h_ao_ao)?;

                        let pw_pattern = &rc.pw_pattern;
                        let pw_indices = &rc.pw_aug_fft_indices;
                        let h0_pw_ref = &cache.h0_pw_ao;
                        let run_c_chunk = |w_idx: usize,
                                           a_start: usize,
                                           a_end: usize|
                         -> Result<
                            Vec<(usize, Vec<Complex64>)>,
                            MixedBasisError,
                        > {
                            let mut out = Vec::with_capacity(a_end.saturating_sub(a_start));
                            if a_start >= a_end {
                                return Ok(out);
                            }
                            let mut w = rc.workers[w_idx].lock().expect("lock");
                            for a in a_start..a_end {
                                let src = psi.column(a);
                                let in_slice = w.in_arr.as_slice_mut().expect("contiguous");
                                for r in 0..n_grid {
                                    in_slice[r] = src[r] * v_vals[r];
                                }
                                let AoFftWorker {
                                    fft,
                                    in_arr,
                                    rec_arr,
                                    ..
                                } = &mut *w;
                                fft.to_reciprocal_pruned(in_arr, pw_pattern, rec_arr)?;
                                let h0_col = h0_pw_ref.column(a);
                                let mut dst = vec![Complex64::default(); n_pw];
                                for (ipw, &idx) in pw_indices.iter().enumerate() {
                                    dst[ipw] = rec_arr[idx] + h0_col[ipw];
                                }
                                out.push((a, dst));
                            }
                            Ok(out)
                        };
                        for cols in
                            parallel_chunk_collect(pool_opt.as_ref(), n_workers, n_ao, run_c_chunk)?
                        {
                            for (a, col) in cols {
                                cache.h_pw_ao.column_mut(a).copy_from_slice(&col);
                            }
                        }
                    }
                }
            } else {
                // Memory-bounded fallback (>1 GB): uses apply_local_block (still skips 100% of aug nonlocal!).
                let mut h_psi_chi = ComplexMatrix::zeros(self.space.n_aug(), n_ao)?;
                self.ham_aug
                    .apply_local_block(&cache.psi_chi, &mut h_psi_chi)?;
                let aug_kin = self.ham_aug.kinetic_diagonal();

                let pw_to_aug = self.space.pw_to_aug();
                for a in 0..n_ao {
                    let src = h_psi_chi.column(a);
                    let h0_col = cache.h0_pw_ao.column(a);
                    let dst = cache.h_pw_ao.column_mut(a);
                    for (ipw, &iaug) in pw_to_aug.iter().enumerate() {
                        dst[ipw] = src[iaug] + h0_col[ipw];
                    }
                }

                let comp_to_aug = self.space.comp_to_aug();
                let mut v_comp = ComplexMatrix::zeros(comp_to_aug.len(), n_ao)?;
                for a in 0..n_ao {
                    let src = h_psi_chi.column(a);
                    let chi_col = self.space.chi().column(a);
                    let dst = v_comp.column_mut(a);
                    for (ic, &iaug) in comp_to_aug.iter().enumerate() {
                        dst[ic] = src[iaug] - aug_kin[iaug] * chi_col[ic];
                    }
                }
                let v_ao_ao = gemm(
                    self.space.chi(),
                    MatrixOp::Adjoint,
                    &v_comp,
                    MatrixOp::Identity,
                )?;
                for (dst, (&v_loc, &h0)) in cache
                    .h_ao_ao
                    .as_mut_slice()
                    .iter_mut()
                    .zip(v_ao_ao.as_slice().iter().zip(cache.h0_ao_ao.as_slice()))
                {
                    *dst = v_loc + h0;
                }
                symmetrize_hermitian(&mut cache.h_ao_ao)?;
            }
        }
        Ok(())
    }

    pub fn lift_block(&self, u_mixed: &ComplexMatrix) -> Result<ComplexMatrix, MixedBasisError> {
        self.space.lift_block(u_mixed)
    }

    pub fn project_block(&self, h_aug: &ComplexMatrix) -> Result<ComplexMatrix, MixedBasisError> {
        self.space.project_block(h_aug)
    }

    /// Reference brute-force application $Q^\dagger H_{\mathrm{aug}} (Q U)$ on the full
    /// augmentation sphere (used as legacy fallback and exactness verification oracle).
    pub fn apply_block_aug_reference(
        &self,
        u_mixed: &ComplexMatrix,
    ) -> Result<ComplexMatrix, MixedBasisError> {
        let psi_aug = self.space.lift_block(u_mixed)?;
        let mut h_psi_aug = ComplexMatrix::zeros(psi_aug.rows(), psi_aug.cols())?;
        self.ham_aug.apply_block(&psi_aug, &mut h_psi_aug)?;
        self.space.project_block(&h_psi_aug)
    }

    /// Apply $H_{\mathrm{mixed}} = Q^\dagger H_{\mathrm{aug}} Q$ into preallocated `out` (`n_mixed × nb`).
    pub fn apply_block_into(
        &self,
        u_mixed: &ComplexMatrix,
        out: &mut ComplexMatrix,
    ) -> Result<(), MixedBasisError> {
        let n_mixed = self.space.n_mixed();
        let nb = u_mixed.cols();
        if u_mixed.rows() != n_mixed || out.rows() != n_mixed || out.cols() != nb {
            return Err(MixedBasisError::Shape(format!(
                "apply_block_into shape mismatch: u={}x{}, out={}x{}, expected rows={n_mixed}",
                u_mixed.rows(),
                nb,
                out.rows(),
                out.cols()
            )));
        }
        if nb == 0 {
            return Ok(());
        }

        if let Some(pw) = &self.pw_op {
            let n_pw = self.space.n_pw();
            let n_ao = self.space.n_ao_kept();

            let mut u_pw = ComplexMatrix::zeros(n_pw, nb)?;
            for b in 0..nb {
                u_pw.column_mut(b)
                    .copy_from_slice(&u_mixed.column(b)[..n_pw]);
            }
            let mut y_pw = ComplexMatrix::zeros(n_pw, nb)?;
            pw.ham_pw.apply_block(&u_pw, &mut y_pw)?;

            if let Some(cache) = &self.ao_cache
                && n_ao > 0
            {
                let mut u_ao = ComplexMatrix::zeros(n_ao, nb)?;
                for b in 0..nb {
                    u_ao.column_mut(b)
                        .copy_from_slice(&u_mixed.column(b)[n_pw..]);
                }
                let pw_from_ao = gemm(
                    &cache.h_pw_ao,
                    MatrixOp::Identity,
                    &u_ao,
                    MatrixOp::Identity,
                )?;
                let ao_from_pw =
                    gemm(&cache.h_pw_ao, MatrixOp::Adjoint, &u_pw, MatrixOp::Identity)?;
                let ao_from_ao = gemm(
                    &cache.h_ao_ao,
                    MatrixOp::Identity,
                    &u_ao,
                    MatrixOp::Identity,
                )?;

                for b in 0..nb {
                    let dst = out.column_mut(b);
                    let yp = y_pw.column(b);
                    let pfa = pw_from_ao.column(b);
                    for i in 0..n_pw {
                        dst[i] = yp[i] + pfa[i];
                    }
                    let afp = ao_from_pw.column(b);
                    let afa = ao_from_ao.column(b);
                    for a in 0..n_ao {
                        dst[n_pw + a] = afp[a] + afa[a];
                    }
                }
            } else {
                for b in 0..nb {
                    out.column_mut(b)[..n_pw].copy_from_slice(y_pw.column(b));
                }
            }
            if let Some(hub) = &self.hubbard {
                hub.apply_add(u_mixed, out)?;
            }
            return Ok(());
        }

        let res = self.apply_block_aug_reference(u_mixed)?;
        out.as_mut_slice().copy_from_slice(res.as_slice());
        if let Some(hub) = &self.hubbard {
            hub.apply_add(u_mixed, out)?;
        }
        Ok(())
    }

    /// Apply $H_{\mathrm{mixed}} = Q^\dagger H_{\mathrm{aug}} Q$ to a block of vectors (`n_mixed × nb`).
    pub fn apply_block(&self, u_mixed: &ComplexMatrix) -> Result<ComplexMatrix, MixedBasisError> {
        let mut out = ComplexMatrix::zeros(self.space.n_mixed(), u_mixed.cols())?;
        self.apply_block_into(u_mixed, &mut out)?;
        Ok(out)
    }

    /// Exact Hamiltonian diagonal preconditioner:
    /// - PW block: `T_pw[g] + v_mean + <G|V_nl|G>` (when block-decomposed)
    /// - AO block: exact `Re(H_AO,AO[a, a])` (when cached, else `chi_kinetic_diag[a] + v_mean`).
    pub fn diagonal_preconditioner(&self) -> Vec<f64> {
        let v = self.ham_aug.local_potential_values();
        let v_mean = if v.is_empty() {
            0.0
        } else {
            v.iter().sum::<f64>() / v.len() as f64
        };
        let mut diag = Vec::with_capacity(self.space.n_mixed());
        if let Some(pw) = &self.pw_op {
            for (&t, &nl_d) in self
                .space
                .pw_kinetic_diag()
                .iter()
                .zip(&pw.pw_nonlocal_diag)
            {
                diag.push(t + v_mean + nl_d);
            }
        } else {
            diag.extend(self.space.pw_kinetic_diag().iter().map(|&t| t + v_mean));
        }
        if let Some(cache) = &self.ao_cache {
            for a in 0..self.space.n_ao_kept() {
                diag.push(cache.h_ao_ao[(a, a)].re);
            }
        } else {
            diag.extend(self.space.chi_kinetic_diag().iter().map(|&t| t + v_mean));
        }
        if let Some(hub) = &self.hubbard {
            hub.add_diagonal(&mut diag);
        }
        diag
    }

    /// Perform one Rayleigh–Ritz subspace diagonalization on an orthonormal starting
    /// basis `basis` (`n_mixed × m`, `m >= nbands`), returning `(X_0, H X_0, m)` so
    /// `solve_reference_davidson` can start directly with `initial_hx = Some(&hx0)`
    /// at zero extra Hamiltonian cost.
    pub fn rayleigh_ritz_start(
        &self,
        basis: &ComplexMatrix,
        nbands: usize,
    ) -> Result<(ComplexMatrix, ComplexMatrix, usize), MixedBasisError> {
        let n = self.space.n_mixed();
        let m = basis.cols();
        if basis.rows() != n || nbands == 0 || nbands > m {
            return Err(MixedBasisError::Shape(format!(
                "rayleigh_ritz_start invalid shape: basis={}x{}, nbands={nbands}, n_mixed={n}",
                basis.rows(),
                m
            )));
        }
        let h_basis = self.apply_block(basis)?;
        let mut h_sub = gemm(basis, MatrixOp::Adjoint, &h_basis, MatrixOp::Identity)?;
        symmetrize_hermitian(&mut h_sub)?;
        let (_evals, evecs) = hermitian_eigh(&h_sub)?;
        let mut y_nb = ComplexMatrix::zeros(m, nbands)?;
        for b in 0..nbands {
            y_nb.column_mut(b).copy_from_slice(evecs.column(b));
        }
        let u0 = gemm(basis, MatrixOp::Identity, &y_nb, MatrixOp::Identity)?;
        let hu0 = gemm(&h_basis, MatrixOp::Identity, &y_nb, MatrixOp::Identity)?;
        Ok((u0, hu0, m))
    }

    /// Solve for the lowest `options.bands` eigenpairs of $H_{\mathrm{mixed}}$ using
    /// BAANDI's tuned complex reference Davidson (`ref_davidson_complex`), or exact dense
    /// diagonalization when `n_mixed <= dense_solver_max_dim`.
    ///
    /// Always computes exact residual norms `||H u_b - eps_b u_b||_2` from the returned
    /// `H X` matrix at zero extra Hamiltonian cost.
    pub fn solve_reference_davidson(
        &self,
        start: &ComplexMatrix,
        initial_hx: Option<&ComplexMatrix>,
        mut options: RefDavidsonOptions,
    ) -> Result<MixedBasisRefEigenSolve, MixedBasisError> {
        let n = self.space.n_mixed();
        let nbands = options.bands;
        if nbands == 0 || nbands > n {
            return Err(MixedBasisError::Shape(format!(
                "solve_reference_davidson requested {nbands} bands for dim {n}"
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
            return Ok(MixedBasisRefEigenSolve {
                eigenvalues: evals,
                eigenvectors: u,
                hx: hu,
                residuals,
                converged: vec![true; nbands],
                iterations: 1,
                h_columns,
                restarts: 0,
                record: None,
            });
        }

        options.return_hx = true;
        let diag = self.diagonal_preconditioner();
        let mut op = MixedBasisOpAdapter {
            ham: self,
            rows: (0..n).collect(),
            pool: self.ham_aug.worker_pool(),
        };
        let sol = ref_davidson_complex::solve_with_initial_hx(
            &SerialLocal,
            &mut op,
            start,
            &diag,
            options,
            initial_hx,
        )?;
        let hx = sol.hx.ok_or_else(|| {
            MixedBasisError::Shape("ref_davidson_complex did not return hx".into())
        })?;
        let residuals = compute_residual_norms(&sol.eigenvectors, &hx, &sol.eigenvalues);
        let iterations = sol.record.iterations.len().max(1);
        let h_columns = sol.record.h_columns;
        let restarts = sol.record.restarts;
        Ok(MixedBasisRefEigenSolve {
            eigenvalues: sol.eigenvalues,
            eigenvectors: sol.eigenvectors,
            hx,
            residuals,
            converged: sol.converged,
            iterations,
            h_columns,
            restarts,
            record: Some(sol.record),
        })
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

        // Build initial orthonormal search basis V without redundant 2x padding when
        // a warm starting block of >= nbands vectors is already supplied.
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| diag[a].total_cmp(&diag[b]).then(a.cmp(&b)));

        let mut v: Option<ComplexMatrix> = None;
        let has_full_warm = initial.is_some_and(|init| init.rows() == n && init.cols() >= nbands);
        if let Some(init) = initial
            && init.rows() == n
            && init.cols() > 0
        {
            let empty = ComplexMatrix::zeros(n, 0)?;
            let orth = orthonormalize_block_against(&empty, init, init.cols())?;
            if orth.cols() > 0 {
                v = Some(orth);
            }
        }
        let target_init = if has_full_warm {
            nbands
        } else {
            (nbands * 2).min(n).max(nbands)
        };
        let cur_cols = v.as_ref().map_or(0, ComplexMatrix::cols);
        if cur_cols < target_init {
            let need = target_init - cur_cols;
            let batch = (need * 2).min(n);
            let mut pad = ComplexMatrix::zeros(n, batch)?;
            for (j, &idx) in order.iter().take(batch).enumerate() {
                pad[(idx, j)] = Complex64::new(1.0, 0.0);
            }
            let empty = ComplexMatrix::zeros(n, 0)?;
            let existing = v.as_ref().unwrap_or(&empty);
            let extra = orthonormalize_block_against(existing, &pad, need)?;
            if extra.cols() > 0 {
                v = Some(match v {
                    Some(prev) => hcat_matrices(&prev, &extra)?,
                    None => extra,
                });
            }
            let mut cur = v.as_ref().map_or(0, ComplexMatrix::cols);
            for &idx in order.iter().skip(batch) {
                if cur >= target_init {
                    break;
                }
                let mut col = ComplexMatrix::zeros(n, 1)?;
                col[(idx, 0)] = Complex64::new(1.0, 0.0);
                let existing = v.as_ref().unwrap_or(&empty);
                let orth = orthonormalize_block_against(existing, &col, 1)?;
                if orth.cols() == 1 {
                    v = Some(match v {
                        Some(prev) => hcat_matrices(&prev, &orth)?,
                        None => orth,
                    });
                    cur += 1;
                }
            }
        }
        let mut v = v.ok_or_else(|| {
            MixedBasisError::Shape(format!(
                "could not form {nbands} orthonormal starting vectors in dimension {n}"
            ))
        })?;
        if v.cols() < nbands {
            return Err(MixedBasisError::Shape(format!(
                "could not form {nbands} orthonormal starting vectors in dimension {n}"
            )));
        }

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

            // Build preconditioned correction block and orthonormalize against V via BLAS3 CGS2.
            let mut cand = ComplexMatrix::zeros(n, active.len())?;
            for (j, &b) in active.iter().enumerate() {
                let u_col = u.column(b);
                let hu_col = hu.column(b);
                let eps = evals[b];
                let dst = cand.column_mut(j);
                for i in 0..n {
                    let r_i = hu_col[i] - eps * u_col[i];
                    let d = diag[i] - eps;
                    let denom = if d.abs() < 0.5 { 0.5 } else { d };
                    dst[i] = r_i / denom;
                }
            }
            let max_add = max_sub.saturating_sub(v.cols()).min(active.len());
            let mut t_mat = if max_add > 0 {
                orthonormalize_block_against(&v, &cand, max_add)?
            } else {
                ComplexMatrix::zeros(n, 0)?
            };

            // Fallback: try raw un-preconditioned residuals if preconditioned ones collapsed.
            if t_mat.cols() == 0 && v.cols() < n && max_add > 0 {
                for (j, &b) in active.iter().enumerate() {
                    let u_col = u.column(b);
                    let hu_col = hu.column(b);
                    let eps = evals[b];
                    let dst = cand.column_mut(j);
                    for i in 0..n {
                        dst[i] = hu_col[i] - eps * u_col[i];
                    }
                }
                t_mat = orthonormalize_block_against(&v, &cand, max_add)?;
            }

            if t_mat.cols() == 0 {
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

/// BLAS3 two-pass classical Gram-Schmidt (CGS2) + Gram eigendecomposition orthonormalizer
/// of candidate block `cand` against existing orthonormal basis `basis`, returning up to
/// `max_out` mutually orthonormal columns orthogonal to `basis`.
fn orthonormalize_block_against(
    basis: &ComplexMatrix,
    cand: &ComplexMatrix,
    max_out: usize,
) -> Result<ComplexMatrix, MixedBasisError> {
    let n = cand.rows();
    let k = cand.cols();
    if k == 0 || max_out == 0 {
        return Ok(ComplexMatrix::zeros(n, 0)?);
    }
    if basis.rows() != n {
        return Err(MixedBasisError::Shape(
            "orthonormalize_block_against row mismatch".into(),
        ));
    }

    let orig_norms: Vec<f64> = (0..k)
        .map(|j| {
            cand.column(j)
                .iter()
                .map(|z| z.norm_sqr())
                .sum::<f64>()
                .sqrt()
        })
        .collect();

    let mut work = cand.clone();
    if basis.cols() > 0 {
        for _pass in 0..2 {
            let overlaps = gemm(basis, MatrixOp::Adjoint, &work, MatrixOp::Identity)?;
            let proj = gemm(basis, MatrixOp::Identity, &overlaps, MatrixOp::Identity)?;
            for (dst, &p) in work.as_mut_slice().iter_mut().zip(proj.as_slice()) {
                *dst -= p;
            }
        }
    }

    // Retain columns with sufficient residual norm and normalize before Gram eigensolve.
    let mut kept_cols: Vec<usize> = Vec::with_capacity(k);
    let mut kept_norms: Vec<f64> = Vec::with_capacity(k);
    for (j, &orig) in orig_norms.iter().enumerate() {
        if !orig.is_finite() || orig <= 1e-15 {
            continue;
        }
        let norm = work
            .column(j)
            .iter()
            .map(|z| z.norm_sqr())
            .sum::<f64>()
            .sqrt();
        if norm.is_finite() && norm > 1e-12 * orig && norm > 1e-14 {
            kept_cols.push(j);
            kept_norms.push(norm);
        }
    }
    if kept_cols.is_empty() {
        return Ok(ComplexMatrix::zeros(n, 0)?);
    }

    let m = kept_cols.len();
    let mut norm_work = ComplexMatrix::zeros(n, m)?;
    for (dst_j, (&src_j, &norm)) in kept_cols.iter().zip(&kept_norms).enumerate() {
        let inv = 1.0 / norm;
        let src = work.column(src_j);
        let dst = norm_work.column_mut(dst_j);
        for i in 0..n {
            dst[i] = src[i] * inv;
        }
    }

    let mut gram = gemm(
        &norm_work,
        MatrixOp::Adjoint,
        &norm_work,
        MatrixOp::Identity,
    )?;
    symmetrize_hermitian(&mut gram)?;
    let (eigs, vecs) = hermitian_eigh(&gram)?;
    let max_eig = eigs.iter().copied().fold(0.0_f64, f64::max);
    if !max_eig.is_finite() || max_eig <= 1e-14 {
        return Ok(ComplexMatrix::zeros(n, 0)?);
    }
    let floor = (1e-12 * max_eig).max(1e-14);
    // Take largest eigenvalues first so the best-conditioned directions are kept when capped by max_out.
    let mut selected: Vec<usize> = eigs
        .iter()
        .enumerate()
        .rev()
        .filter_map(|(i, &lam)| (lam > floor).then_some(i))
        .take(max_out)
        .collect();
    selected.reverse();
    if selected.is_empty() {
        return Ok(ComplexMatrix::zeros(n, 0)?);
    }

    let mut x = ComplexMatrix::zeros(m, selected.len())?;
    for (dst_j, &orig_j) in selected.iter().enumerate() {
        let inv_sqrt = 1.0 / eigs[orig_j].sqrt();
        let src = vecs.column(orig_j);
        let dst = x.column_mut(dst_j);
        for i in 0..m {
            dst[i] = src[i] * inv_sqrt;
        }
    }
    let mut orth = gemm(&norm_work, MatrixOp::Identity, &x, MatrixOp::Identity)?;

    // One final re-orthogonalization polish against `basis` for machine-precision orthogonality.
    if basis.cols() > 0 {
        let overlaps = gemm(basis, MatrixOp::Adjoint, &orth, MatrixOp::Identity)?;
        let proj = gemm(basis, MatrixOp::Identity, &overlaps, MatrixOp::Identity)?;
        for (dst, &p) in orth.as_mut_slice().iter_mut().zip(proj.as_slice()) {
            *dst -= p;
        }
        for j in 0..orth.cols() {
            let norm = orth
                .column(j)
                .iter()
                .map(|z| z.norm_sqr())
                .sum::<f64>()
                .sqrt();
            if norm.is_finite() && norm > 1e-14 {
                let inv = 1.0 / norm;
                for z in orth.column_mut(j) {
                    *z *= inv;
                }
            }
        }
    }

    Ok(orth)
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

/// Validate truncation policy for Pulay forces and return the active dropped eigenmode indices.
pub(crate) fn validate_pulay_truncation(
    space: &MixedBasisSpace,
    policy: TruncationForcePolicy,
) -> Result<Vec<usize>, MixedBasisError> {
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
    Ok(dropped_active)
}

/// Evaluate exact raw Pulay + Daleckii-Krein forces from pre-contracted complement residual projections:
/// - `proj_axes[alpha]` (`n_ao_raw × nb`): $\tilde{\Phi}^\dagger \mathrm{diag}(k_\alpha + G_\alpha)\, r_{\mathrm{comp}}$
/// - `drop_overlaps` (`n_drop × nb`, required iff `!dropped_active.is_empty()`):
///   $(\tilde{\Phi} V_{\mathrm{drop}})^\dagger r_{\mathrm{comp}}$.
pub(crate) fn pulay_forces_from_contractions(
    space: &MixedBasisSpace,
    u_mixed: &ComplexMatrix,
    occupations: &[f64],
    weight_k: f64,
    dropped_active: &[usize],
    proj_axes: &[ComplexMatrix; 3],
    drop_overlaps: Option<&ComplexMatrix>,
) -> Result<Vec<[f64; 3]>, MixedBasisError> {
    let nb = u_mixed.cols();
    let mut forces = vec![[0.0_f64; 3]; space.n_atoms];
    if space.n_ao_kept == 0 || nb == 0 {
        return Ok(forces);
    }

    // Extract AO coordinates u_ao (n_ao_kept × nb) and raw AO coordinates d_raw = x_orth * u_ao.
    let mut u_ao = ComplexMatrix::zeros(space.n_ao_kept, nb)?;
    for n in 0..nb {
        u_ao.column_mut(n)
            .copy_from_slice(&u_mixed.column(n)[space.n_pw..]);
    }
    let d_raw = gemm(&space.x_orth, MatrixOp::Identity, &u_ao, MatrixOp::Identity)?;

    // Raw Pulay force: +2 w_k sum_n f_n sum_{mu in I} Im[ d_raw[mu,n]^* * proj_axes[axis][mu,n] ].
    for (axis, proj) in proj_axes.iter().enumerate() {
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
        let drop_overlaps = drop_overlaps.ok_or_else(|| {
            MixedBasisError::Shape(
                "pulay_forces_from_contractions missing drop_overlaps for truncated basis".into(),
            )
        })?;
        // d_can = W_chi * u_ao (n_ao_kept × nb), corresponding to canonical basis V_+ Λ_+^{-1/2}.
        let d_can = gemm(&space.w_chi, MatrixOp::Identity, &u_ao, MatrixOp::Identity)?;
        let n_drop = dropped_active.len();
        let n_comp = space.comp_to_aug.len();

        let mut v_drop = ComplexMatrix::zeros(space.n_ao_raw, n_drop)?;
        for (jb, &b) in dropped_active.iter().enumerate() {
            v_drop.column_mut(jb).copy_from_slice(space.v_all.column(b));
        }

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

/// Skew-Hermitian gauge-invariance diagnostic for a complement Pulay residual
/// $r_{\mathrm{comp}}$ at one $\mathbf{k}$-point (#200 §§3.3, 5.1).
///
/// Separately reports:
/// - the **sufficient** SCF stationarity residual $\chi^\dagger r^{\mathrm{comp}} = 0$ (§5.1a), and
/// - the **exact per-state** skew-Hermitian gauge leakage
///   $\|y_n u_{\mathrm{AO},n}^\dagger - u_{\mathrm{AO},n} y_n^\dagger\|_F$ with
///   $y_n = \chi^\dagger r_n^{\mathrm{comp}}$ (§5.1b), avoiding any false converse
///   when $y_n = \alpha u_{\mathrm{AO},n}$ ($\alpha \in \mathbb{R}$).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PulayGaugeDiagnostic {
    /// $\max_{n : f_n > 0} \|\chi^\dagger r_n^{\mathrm{comp}}\|_2$ (Ha).
    pub max_chi_dag_r_norm: f64,
    /// $\max_{n : f_n > 0} \sup_{\|A\|_F = 1,\, A = -A^\dagger}
    /// |2\operatorname{Re}\langle \chi A u_{\mathrm{AO},n} \mid r_n^{\mathrm{comp}} \rangle|$ (Ha).
    pub max_skew_gauge_leakage: f64,
    /// Weighted sum $\sum_{n : f_n > 0} w_k f_n \|y_n u_{\mathrm{AO},n}^\dagger - u_{\mathrm{AO},n} y_n^\dagger\|_F$ (Ha).
    pub weighted_skew_gauge_leakage: f64,
}

/// Compute [`PulayGaugeDiagnostic`] from the pre-reduced projection
/// $Y = \chi^\dagger r_{\mathrm{comp}}$ (`n_ao_kept × nb`) and mixed-basis orbitals `u_mixed`.
pub fn pulay_gauge_diagnostic_from_chi_projection(
    space: &MixedBasisSpace,
    u_mixed: &ComplexMatrix,
    chi_dag_r: &ComplexMatrix,
    occupations: &[f64],
    weight_k: f64,
) -> Result<PulayGaugeDiagnostic, MixedBasisError> {
    let nb = u_mixed.cols();
    if u_mixed.rows() != space.n_mixed()
        || chi_dag_r.rows() != space.n_ao_kept
        || chi_dag_r.cols() != nb
        || occupations.len() != nb
    {
        return Err(MixedBasisError::Shape(format!(
            "pulay_gauge_diagnostic shape mismatch: u={}x{}, chi_dag_r={}x{}, n_mixed={}, n_ao_kept={}, occ={}",
            u_mixed.rows(),
            nb,
            chi_dag_r.rows(),
            chi_dag_r.cols(),
            space.n_mixed(),
            space.n_ao_kept,
            occupations.len(),
        )));
    }
    if !weight_k.is_finite()
        || weight_k < 0.0
        || occupations.iter().any(|x| !x.is_finite() || *x < 0.0)
        || chi_dag_r
            .as_slice()
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        || u_mixed
            .as_slice()
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err(MixedBasisError::NonFinite(
            "pulay_gauge_diagnostic received non-finite input".into(),
        ));
    }

    let mut diag = PulayGaugeDiagnostic::default();
    if space.n_ao_kept == 0 || nb == 0 {
        return Ok(diag);
    }

    for (n, &f_n) in occupations.iter().enumerate() {
        if f_n == 0.0 {
            continue;
        }
        let x = &u_mixed.column(n)[space.n_pw..];
        let y = chi_dag_r.column(n);
        let mut x_norm2 = 0.0_f64;
        let mut y_norm2 = 0.0_f64;
        let mut xy = Complex64::default();
        for (&xj, &yj) in x.iter().zip(y.iter()) {
            x_norm2 += xj.norm_sqr();
            y_norm2 += yj.norm_sqr();
            xy += xj.conj() * yj;
        }
        let y_norm = y_norm2.sqrt();
        // ||y x^dag - x y^dag||_F^2 = 2 ||x||^2 ||y||^2 - 2 Re[(x^dag y)^2].
        let leak_sq = (2.0 * x_norm2 * y_norm2 - 2.0 * (xy * xy).re).max(0.0);
        let leak = leak_sq.sqrt();
        if !y_norm.is_finite() || !leak.is_finite() {
            return Err(MixedBasisError::NonFinite(
                "pulay_gauge_diagnostic produced non-finite norm".into(),
            ));
        }
        diag.max_chi_dag_r_norm = diag.max_chi_dag_r_norm.max(y_norm);
        diag.max_skew_gauge_leakage = diag.max_skew_gauge_leakage.max(leak);
        diag.weighted_skew_gauge_leakage += weight_k * f_n * leak;
    }
    Ok(diag)
}

/// Compute [`PulayGaugeDiagnostic`] directly from a full complement residual
/// `r_comp` (`n_comp × nb`).
pub fn pulay_gauge_diagnostic(
    space: &MixedBasisSpace,
    u_mixed: &ComplexMatrix,
    r_comp: &ComplexMatrix,
    occupations: &[f64],
    weight_k: f64,
) -> Result<PulayGaugeDiagnostic, MixedBasisError> {
    let nb = u_mixed.cols();
    if r_comp.rows() != space.comp_to_aug.len() || r_comp.cols() != nb {
        return Err(MixedBasisError::Shape(format!(
            "pulay_gauge_diagnostic r_comp shape mismatch: {}x{}, expected {}x{}",
            r_comp.rows(),
            r_comp.cols(),
            space.comp_to_aug.len(),
            nb,
        )));
    }
    if space.n_ao_kept == 0 || nb == 0 {
        return pulay_gauge_diagnostic_from_chi_projection(
            space,
            u_mixed,
            &ComplexMatrix::zeros(space.n_ao_kept, nb)?,
            occupations,
            weight_k,
        );
    }
    let chi_dag_r = gemm(&space.chi, MatrixOp::Adjoint, r_comp, MatrixOp::Identity)?;
    pulay_gauge_diagnostic_from_chi_projection(space, u_mixed, &chi_dag_r, occupations, weight_k)
}

/// Compute the MPI-reduced complement projection $\chi^\dagger r_{\mathrm{comp}}$ (`n_ao_kept × nb`)
/// from rank-owned complement rows `comp_hits` (indices into `0..space.n_comp()`).
pub fn chi_projection_from_owned_comp_residual_distributed<K: Collective>(
    comm: &K,
    space: &MixedBasisSpace,
    comp_hits: &[usize],
    r_comp_owned: &ComplexMatrix,
) -> Result<ComplexMatrix, MixedBasisError> {
    let nb = r_comp_owned.cols();
    let n_comp = space.comp_to_aug.len();
    let local_res = (|| -> Result<ComplexMatrix, MixedBasisError> {
        if r_comp_owned.rows() != comp_hits.len() {
            return Err(MixedBasisError::Shape(format!(
                "chi_projection_from_owned_comp_residual_distributed rows {} != comp_hits {}",
                r_comp_owned.rows(),
                comp_hits.len(),
            )));
        }
        if comp_hits.iter().any(|&ic| ic >= n_comp) {
            return Err(MixedBasisError::Shape(
                "chi_projection_from_owned_comp_residual_distributed comp_hit out of range".into(),
            ));
        }
        if space.n_ao_kept == 0 || nb == 0 || comp_hits.is_empty() {
            return ComplexMatrix::zeros(space.n_ao_kept, nb).map_err(MixedBasisError::from);
        }
        let mut chi_sub = ComplexMatrix::zeros(comp_hits.len(), space.n_ao_kept)?;
        for j in 0..space.n_ao_kept {
            let src = space.chi.column(j);
            let dst = chi_sub.column_mut(j);
            for (r, &ic) in comp_hits.iter().enumerate() {
                dst[r] = src[ic];
            }
        }
        gemm(
            &chi_sub,
            MatrixOp::Adjoint,
            r_comp_owned,
            MatrixOp::Identity,
        )
        .map_err(MixedBasisError::from)
    })();

    if comm.size() > 1 {
        let mut err_flag = [0.0_f64];
        comm.tree_sum_f64(&[f64::from(local_res.is_err())], &mut err_flag)
            .map_err(|e| MixedBasisError::Shape(format!("chi_projection agree: {e}")))?;
        let local = local_res?;
        if err_flag[0] != 0.0 {
            return Err(MixedBasisError::Shape(
                "chi_projection_from_owned_comp_residual_distributed failed on another MPI rank"
                    .into(),
            ));
        }
        let send_f: Vec<f64> = local.as_slice().iter().flat_map(|z| [z.re, z.im]).collect();
        let mut recv_f = vec![0.0_f64; send_f.len()];
        comm.tree_sum_f64(&send_f, &mut recv_f)
            .map_err(|e| MixedBasisError::Shape(format!("chi_projection tree_sum: {e}")))?;
        let data: Vec<Complex64> = recv_f
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| Complex64::new(pair[0], pair[1]))
            .collect();
        ComplexMatrix::new(space.n_ao_kept, nb, data).map_err(MixedBasisError::from)
    } else {
        local_res
    }
}

/// Evaluate exact raw Pulay + Daleckii–Krein forces from an arbitrary full complement residual
/// `r_comp` (`n_comp × nb`), supporting both full combined residuals
/// $(\hat{H}_{\mathrm{KS}} + \hat{V}_U - \varepsilon)\psi^{\mathrm{comp}}$ and linear additive
/// residual terms such as $\eta_U^{\mathrm{comp}} = (\hat{V}_U \psi)^{\mathrm{comp}}$.
pub fn pulay_forces_from_comp_residual(
    space: &MixedBasisSpace,
    u_mixed: &ComplexMatrix,
    r_comp: &ComplexMatrix,
    occupations: &[f64],
    weight_k: f64,
    policy: TruncationForcePolicy,
) -> Result<Vec<[f64; 3]>, MixedBasisError> {
    let nb = u_mixed.cols();
    let n_comp = space.comp_to_aug.len();
    if u_mixed.rows() != space.n_mixed()
        || r_comp.rows() != n_comp
        || r_comp.cols() != nb
        || occupations.len() != nb
    {
        return Err(MixedBasisError::Shape(format!(
            "pulay_forces_from_comp_residual shape mismatch: u={}x{}, r_comp={}x{}, n_mixed={}, n_comp={}, occ={}",
            u_mixed.rows(),
            nb,
            r_comp.rows(),
            r_comp.cols(),
            space.n_mixed(),
            n_comp,
            occupations.len(),
        )));
    }
    if !weight_k.is_finite()
        || weight_k < 0.0
        || occupations.iter().any(|x| !x.is_finite() || *x < 0.0)
        || r_comp
            .as_slice()
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err(MixedBasisError::NonFinite(
            "pulay_forces_from_comp_residual received invalid weight, occupation, or residual"
                .into(),
        ));
    }

    if space.n_ao_raw == 0 || n_comp == 0 || nb == 0 {
        return Ok(vec![[0.0_f64; 3]; space.n_atoms]);
    }
    let dropped_active = validate_pulay_truncation(space, policy)?;
    if space.n_ao_kept == 0 {
        return Ok(vec![[0.0_f64; 3]; space.n_atoms]);
    }

    let mut q_r_comp = ComplexMatrix::zeros(n_comp, nb)?;
    let mut proj_axes_vec = Vec::with_capacity(3);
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
        proj_axes_vec.push(gemm(
            &space.phi_comp,
            MatrixOp::Adjoint,
            &q_r_comp,
            MatrixOp::Identity,
        )?);
    }
    let proj_axes: [ComplexMatrix; 3] = proj_axes_vec.try_into().map_err(|_| {
        MixedBasisError::Shape(
            "pulay_forces_from_comp_residual internal axis count mismatch".into(),
        )
    })?;

    let drop_overlaps = if !dropped_active.is_empty() {
        let n_drop = dropped_active.len();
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
        Some(gemm(
            &psi_drop,
            MatrixOp::Adjoint,
            r_comp,
            MatrixOp::Identity,
        )?)
    } else {
        None
    };

    pulay_forces_from_contractions(
        space,
        u_mixed,
        occupations,
        weight_k,
        &dropped_active,
        &proj_axes,
        drop_overlaps.as_ref(),
    )
}

/// MPI-distributed Pulay force evaluation from rank-owned complement residual rows `comp_hits`
/// (indices into `0..space.n_comp()`), reducing `proj_axes` and optional Daleckii–Krein
/// `drop_overlaps` across ranks via `tree_sum_f64` before calling [`pulay_forces_from_contractions`].
#[allow(clippy::too_many_arguments)]
pub fn pulay_forces_from_owned_comp_residual_distributed<K: Collective>(
    comm: &K,
    space: &MixedBasisSpace,
    comp_hits: &[usize],
    u_mixed: &ComplexMatrix,
    r_comp_owned: &ComplexMatrix,
    occupations: &[f64],
    weight_k: f64,
    policy: TruncationForcePolicy,
) -> Result<Vec<[f64; 3]>, MixedBasisError> {
    let nb = u_mixed.cols();
    let n_comp = space.comp_to_aug.len();
    let local_check: Result<(), MixedBasisError> = (|| {
        if u_mixed.rows() != space.n_mixed()
            || r_comp_owned.rows() != comp_hits.len()
            || r_comp_owned.cols() != nb
            || occupations.len() != nb
            || comp_hits.iter().any(|&ic| ic >= n_comp)
        {
            return Err(MixedBasisError::Shape(format!(
                "pulay_forces_from_owned_comp_residual_distributed shape mismatch: u={}x{}, r_owned={}x{}, comp_hits={}, n_mixed={}, n_comp={}, occ={}",
                u_mixed.rows(),
                nb,
                r_comp_owned.rows(),
                r_comp_owned.cols(),
                comp_hits.len(),
                space.n_mixed(),
                n_comp,
                occupations.len(),
            )));
        }
        if !weight_k.is_finite()
            || weight_k < 0.0
            || occupations.iter().any(|x| !x.is_finite() || *x < 0.0)
            || r_comp_owned
                .as_slice()
                .iter()
                .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(MixedBasisError::NonFinite(
                "pulay_forces_from_owned_comp_residual_distributed received non-finite input"
                    .into(),
            ));
        }
        Ok(())
    })();
    if comm.size() > 1 {
        let mut err_flag = [0.0_f64];
        comm.tree_sum_f64(&[f64::from(local_check.is_err())], &mut err_flag)
            .map_err(|e| MixedBasisError::Shape(format!("pulay_owned validation agree: {e}")))?;
        local_check?;
        if err_flag[0] != 0.0 {
            return Err(MixedBasisError::Shape(
                "pulay_forces_from_owned_comp_residual_distributed validation failed on another MPI rank"
                    .into(),
            ));
        }
    } else {
        local_check?;
    }

    if space.n_ao_raw == 0 || n_comp == 0 || nb == 0 {
        return Ok(vec![[0.0_f64; 3]; space.n_atoms]);
    }
    let dropped_active = validate_pulay_truncation(space, policy)?;
    if space.n_ao_kept == 0 {
        return Ok(vec![[0.0_f64; 3]; space.n_atoms]);
    }

    let n_ao_raw = space.n_ao_raw;
    let n_drop = dropped_active.len();
    let local_contractions =
        (|| -> Result<([ComplexMatrix; 3], Option<ComplexMatrix>), MixedBasisError> {
            if comp_hits.is_empty() {
                let zeros = [
                    ComplexMatrix::zeros(n_ao_raw, nb)?,
                    ComplexMatrix::zeros(n_ao_raw, nb)?,
                    ComplexMatrix::zeros(n_ao_raw, nb)?,
                ];
                let drop_z = if n_drop > 0 {
                    Some(ComplexMatrix::zeros(n_drop, nb)?)
                } else {
                    None
                };
                return Ok((zeros, drop_z));
            }

            let n_hits = comp_hits.len();
            let mut phi_sub = ComplexMatrix::zeros(n_hits, n_ao_raw)?;
            for mu in 0..n_ao_raw {
                let src = space.phi_comp.column(mu);
                let dst = phi_sub.column_mut(mu);
                for (r, &ic) in comp_hits.iter().enumerate() {
                    dst[r] = src[ic];
                }
            }

            let mut q_r = ComplexMatrix::zeros(n_hits, nb)?;
            let mut proj_vec = Vec::with_capacity(3);
            for axis in [0usize, 1, 2] {
                for (n, &f_n) in occupations.iter().enumerate() {
                    if f_n == 0.0 {
                        q_r.column_mut(n).fill(Complex64::default());
                        continue;
                    }
                    let r_col = r_comp_owned.column(n);
                    let dst = q_r.column_mut(n);
                    for (r, &ic) in comp_hits.iter().enumerate() {
                        dst[r] = r_col[r] * space.comp_momenta[ic][axis];
                    }
                }
                proj_vec.push(gemm(&phi_sub, MatrixOp::Adjoint, &q_r, MatrixOp::Identity)?);
            }
            let proj_arr: [ComplexMatrix; 3] = proj_vec.try_into().map_err(|_| {
                MixedBasisError::Shape("pulay_owned internal axis count mismatch".into())
            })?;

            let drop_loc = if n_drop > 0 {
                let mut v_drop = ComplexMatrix::zeros(n_ao_raw, n_drop)?;
                for (jb, &b) in dropped_active.iter().enumerate() {
                    v_drop.column_mut(jb).copy_from_slice(space.v_all.column(b));
                }
                let psi_drop_sub = gemm(&phi_sub, MatrixOp::Identity, &v_drop, MatrixOp::Identity)?;
                Some(gemm(
                    &psi_drop_sub,
                    MatrixOp::Adjoint,
                    r_comp_owned,
                    MatrixOp::Identity,
                )?)
            } else {
                None
            };
            Ok((proj_arr, drop_loc))
        })();

    let (proj_global, drop_global) = if comm.size() > 1 {
        let mut err_flag = [0.0_f64];
        comm.tree_sum_f64(&[f64::from(local_contractions.is_err())], &mut err_flag)
            .map_err(|e| MixedBasisError::Shape(format!("pulay_owned contract agree: {e}")))?;
        let local = local_contractions?;
        if err_flag[0] != 0.0 {
            return Err(MixedBasisError::Shape(
                "pulay_forces_from_owned_comp_residual_distributed failed on another MPI rank"
                    .into(),
            ));
        }
        let block_len = n_ao_raw * nb;
        let drop_len = n_drop * nb;
        let mut send_f = Vec::with_capacity(2 * (3 * block_len + drop_len));
        for mat in &local.0 {
            for z in mat.as_slice() {
                send_f.push(z.re);
                send_f.push(z.im);
            }
        }
        if let Some(dmat) = local.1.as_ref() {
            for z in dmat.as_slice() {
                send_f.push(z.re);
                send_f.push(z.im);
            }
        }
        let mut recv_f = vec![0.0_f64; send_f.len()];
        comm.tree_sum_f64(&send_f, &mut recv_f)
            .map_err(|e| MixedBasisError::Shape(format!("pulay_owned tree_sum: {e}")))?;
        let recv_c: Vec<Complex64> = recv_f
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| Complex64::new(pair[0], pair[1]))
            .collect();
        let p0 = ComplexMatrix::new(n_ao_raw, nb, recv_c[..block_len].to_vec())?;
        let p1 = ComplexMatrix::new(n_ao_raw, nb, recv_c[block_len..2 * block_len].to_vec())?;
        let p2 = ComplexMatrix::new(n_ao_raw, nb, recv_c[2 * block_len..3 * block_len].to_vec())?;
        let d_opt = if n_drop > 0 {
            Some(ComplexMatrix::new(
                n_drop,
                nb,
                recv_c[3 * block_len..].to_vec(),
            )?)
        } else {
            None
        };
        ([p0, p1, p2], d_opt)
    } else {
        local_contractions?
    };

    pulay_forces_from_contractions(
        space,
        u_mixed,
        occupations,
        weight_k,
        &dropped_active,
        &proj_global,
        drop_global.as_ref(),
    )
}

/// Evaluate exact analytic mixed-basis Pulay forces at a single Bloch wavevector $\mathbf{k}$
/// with an optional extra augmentation-space potential action on the complement shell
/// `extra_r_comp` (`n_comp × nb`, e.g., $(\hat{V}_U \psi)^{\mathrm{comp}}$ for PW+AO DFT+U),
/// returning both the exact single-pass Pulay force and the [`PulayGaugeDiagnostic`]
/// for the combined residual $r_{\mathrm{comp}} = (\hat{H}_{\mathrm{aug}} - \varepsilon)\psi^{\mathrm{comp}} + \text{extra\_r\_comp}$
/// (#200 §§3.3, 5.1).
#[allow(clippy::too_many_arguments)]
pub fn pulay_forces_at_k_with_extra_residual(
    space: &MixedBasisSpace,
    ham_aug: &Hamiltonian,
    u_mixed: &ComplexMatrix,
    eigenvalues: &[f64],
    occupations: &[f64],
    weight_k: f64,
    policy: TruncationForcePolicy,
    extra_r_comp: Option<&ComplexMatrix>,
) -> Result<(Vec<[f64; 3]>, PulayGaugeDiagnostic), MixedBasisError> {
    let nb = u_mixed.cols();
    let n_comp = space.comp_to_aug.len();
    if u_mixed.rows() != space.n_mixed()
        || eigenvalues.len() != nb
        || occupations.len() != nb
        || ham_aug.dimension() != space.n_aug()
    {
        return Err(MixedBasisError::Shape(format!(
            "pulay_forces_at_k_with_extra_residual shape mismatch: u={}x{}, n_mixed={}, evals={}, occ={}, ham={}/{}",
            u_mixed.rows(),
            nb,
            space.n_mixed(),
            eigenvalues.len(),
            occupations.len(),
            ham_aug.dimension(),
            space.n_aug()
        )));
    }
    if let Some(extra) = extra_r_comp
        && (extra.rows() != n_comp || extra.cols() != nb)
    {
        return Err(MixedBasisError::Shape(format!(
            "pulay_forces_at_k_with_extra_residual extra_r_comp shape mismatch: {}x{}, expected {}x{}",
            extra.rows(),
            extra.cols(),
            n_comp,
            nb,
        )));
    }
    if !weight_k.is_finite()
        || weight_k < 0.0
        || eigenvalues.iter().any(|x| !x.is_finite())
        || occupations.iter().any(|x| !x.is_finite() || *x < 0.0)
        || extra_r_comp.is_some_and(|e| {
            e.as_slice()
                .iter()
                .any(|z| !z.re.is_finite() || !z.im.is_finite())
        })
    {
        return Err(MixedBasisError::NonFinite(
            "pulay_forces_at_k_with_extra_residual received invalid weight, eigenvalue, occupation, or residual"
                .into(),
        ));
    }

    if space.n_ao_raw == 0 || n_comp == 0 || nb == 0 {
        return Ok((
            vec![[0.0_f64; 3]; space.n_atoms],
            PulayGaugeDiagnostic::default(),
        ));
    }
    let _dropped = validate_pulay_truncation(space, policy)?;
    if space.n_ao_kept == 0 {
        return Ok((
            vec![[0.0_f64; 3]; space.n_atoms],
            PulayGaugeDiagnostic::default(),
        ));
    }

    // Lift and apply H_aug ONCE to obtain r_comp = (H_aug - eps) psi_aug + extra_r_comp.
    let psi_aug = space.lift_block(u_mixed)?;
    let mut h_psi_aug = ComplexMatrix::zeros(psi_aug.rows(), nb)?;
    ham_aug.apply_block(&psi_aug, &mut h_psi_aug)?;

    let mut r_comp = ComplexMatrix::zeros(n_comp, nb)?;
    for n in 0..nb {
        if occupations[n] == 0.0 {
            continue;
        }
        let eps = eigenvalues[n];
        let psi_col = psi_aug.column(n);
        let h_col = h_psi_aug.column(n);
        let r_col = r_comp.column_mut(n);
        if let Some(extra) = extra_r_comp {
            let e_col = extra.column(n);
            for (ic, &iaug) in space.comp_to_aug.iter().enumerate() {
                r_col[ic] = h_col[iaug] - eps * psi_col[iaug] + e_col[ic];
            }
        } else {
            for (ic, &iaug) in space.comp_to_aug.iter().enumerate() {
                r_col[ic] = h_col[iaug] - eps * psi_col[iaug];
            }
        }
    }

    let gauge = pulay_gauge_diagnostic(space, u_mixed, &r_comp, occupations, weight_k)?;
    let forces =
        pulay_forces_from_comp_residual(space, u_mixed, &r_comp, occupations, weight_k, policy)?;
    Ok((forces, gauge))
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

    if space.n_ao_raw == 0 || space.comp_to_aug.is_empty() || nb == 0 {
        return Ok(vec![[0.0_f64; 3]; space.n_atoms]);
    }

    let _dropped_active = validate_pulay_truncation(space, policy)?;

    if space.n_ao_kept == 0 {
        return Ok(vec![[0.0_f64; 3]; space.n_atoms]);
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

    pulay_forces_from_comp_residual(space, u_mixed, &r_comp, occupations, weight_k, policy)
}

/// Assemble the momentum-gradient matrices $D^\beta(\mathbf{q}, \mu) =
/// (-i)^l e^{-i\mathbf{q}\cdot\mathbf{R}_I} \Omega^{-1/2} \partial_{q_\beta}[f_{\mathrm{chan}}(q) Y_{lm}(\hat{\mathbf{q}})]$
/// for $\beta \in \{0, 1, 2\}$ on `momenta` in input-atom / channel / `m = -l..=l` order.
/// Because $\mathbf{q}(\varepsilon)\cdot\mathbf{R}_I(\varepsilon)$ is invariant under frozen-Miller strain,
/// the phase factor $e^{-i\mathbf{q}\cdot\mathbf{R}_I}$ does not differentiate under strain.
fn assemble_atomic_momentum_gradients(
    cell: &Cell,
    momenta: &[[f64; 3]],
    atoms: &[Atom],
    species_channels: &HashMap<&str, Vec<RadialChannel<'_>>>,
) -> Result<[ComplexMatrix; 3], MixedBasisError> {
    let n_g = momenta.len();
    let mut n_ao_raw = 0usize;
    for atom in atoms {
        let Some(chans) = species_channels.get(atom.species.as_str()) else {
            return Err(MixedBasisError::UnknownSpecies(atom.species.clone()));
        };
        for ch in chans {
            n_ao_raw += 2 * ch.l() + 1;
        }
    }

    let volume = cell.volume_bohr3();
    if !volume.is_finite() || volume <= 0.0 {
        return Err(MixedBasisError::InvalidConfig(
            "cell volume must be finite and positive".into(),
        ));
    }
    if n_ao_raw == 0 || n_g == 0 {
        return Ok([
            ComplexMatrix::zeros(n_g, n_ao_raw)?,
            ComplexMatrix::zeros(n_g, n_ao_raw)?,
            ComplexMatrix::zeros(n_g, n_ao_raw)?,
        ]);
    }

    let inv_sqrt_vol = 1.0 / volume.sqrt();

    // Deduplicate unique |q|^2 shells so radial quadrature runs once per shell per channel.
    let mut unique_q: Vec<f64> = Vec::new();
    let mut g_to_shell = vec![0usize; n_g];
    let mut shell_map: HashMap<u64, usize> = HashMap::new();
    for (ig, q_vec) in momenta.iter().enumerate() {
        let q2 = q_vec[0] * q_vec[0] + q_vec[1] * q_vec[1] + q_vec[2] * q_vec[2];
        let bits = q2.to_bits();
        let sid = match shell_map.get(&bits) {
            Some(&id) => id,
            None => {
                let id = unique_q.len();
                unique_q.push(q2.sqrt());
                shell_map.insert(bits, id);
                id
            }
        };
        g_to_shell[ig] = sid;
    }

    type ChannelGrad = (usize, [Vec<f64>; 3]);
    // Precompute per-species, per-channel, per-m gradient arrays d_ry[beta][mi * n_g + ig].
    let mut species_d_ry: HashMap<&str, Vec<ChannelGrad>> = HashMap::new();
    for (&label, chans) in species_channels {
        let mut per_chan = Vec::with_capacity(chans.len());
        for ch in chans {
            let l = ch.l();
            let ms = 2 * l + 1;
            let mut radial_by_shell = Vec::with_capacity(unique_q.len());
            for &q in &unique_q {
                let (val, slope) = ch.eval_with_slope(q)?;
                radial_by_shell.push((val * inv_sqrt_vol, slope * inv_sqrt_vol));
            }
            let mut d_ry = [
                vec![0.0_f64; ms * n_g],
                vec![0.0_f64; ms * n_g],
                vec![0.0_f64; ms * n_g],
            ];
            for (ig, &q_vec) in momenta.iter().enumerate() {
                let sid = g_to_shell[ig];
                let q = unique_q[sid];
                let (f_val, f_slope) = radial_by_shell[sid];
                for (mi, m) in (-(l as isize)..=l as isize).enumerate() {
                    let idx = mi * n_g + ig;
                    if q > 0.0 {
                        let (y, dy) = crate::stress::harmonic(l, m, q_vec);
                        for beta in 0..3 {
                            d_ry[beta][idx] = f_slope * (q_vec[beta] / q) * y + f_val * dy[beta];
                        }
                    } else if l == 1 {
                        // Limit q -> 0 of d/dq_beta [f_1(q) Y_{1m}(q_hat)] = f_1'(0) * d/dq_beta (q Y_{1m}).
                        let c1 = (3.0 / (4.0 * PI)).sqrt();
                        match m {
                            -1 => d_ry[1][idx] = f_slope * c1,
                            0 => d_ry[2][idx] = f_slope * c1,
                            1 => d_ry[0][idx] = f_slope * c1,
                            _ => unreachable!(),
                        }
                    }
                }
            }
            per_chan.push((l, d_ry));
        }
        species_d_ry.insert(label, per_chan);
    }

    let mut d_phi = [
        ComplexMatrix::zeros(n_g, n_ao_raw)?,
        ComplexMatrix::zeros(n_g, n_ao_raw)?,
        ComplexMatrix::zeros(n_g, n_ao_raw)?,
    ];
    let mut col_idx = 0usize;
    let mut phases = vec![Complex64::default(); n_g];
    for (atom_idx, atom) in atoms.iter().enumerate() {
        if atom.fractional_position.iter().any(|x| !x.is_finite()) {
            return Err(MixedBasisError::NonFinite(format!(
                "atom {atom_idx} has non-finite fractional position"
            )));
        }
        let wrapped = atom.fractional_position.map(|x| x.rem_euclid(1.0));
        let pos = cell.fractional_to_cartesian_bohr(wrapped);
        let chans = &species_d_ry[atom.species.as_str()];
        if chans.is_empty() {
            continue;
        }
        for (ph, q_vec) in phases.iter_mut().zip(momenta) {
            let angle = q_vec[0] * pos[0] + q_vec[1] * pos[1] + q_vec[2] * pos[2];
            *ph = Complex64::from_polar(1.0, -angle);
        }
        for (l, d_ry) in chans {
            let prefactor = Complex64::new(0.0, -1.0).powu(*l as u32);
            let ms = 2 * l + 1;
            for mi in 0..ms {
                for beta in 0..3 {
                    let slice = &d_ry[beta][mi * n_g..(mi + 1) * n_g];
                    let col = d_phi[beta].column_mut(col_idx);
                    for ig in 0..n_g {
                        col[ig] = prefactor * phases[ig] * slice[ig];
                    }
                }
                col_idx += 1;
            }
        }
    }
    debug_assert_eq!(col_idx, n_ao_raw);
    Ok(d_phi)
}

/// Diagnostic summary of the #200 §3.3 gauge-stationarity condition
/// $\chi^\dagger r^{\mathrm{comp}} = 0$ during frozen-Miller mixed-basis Pulay stress evaluation.
///
/// By SCF stationarity $Q_k^\dagger (\hat{H}_{\mathrm{KS}} + \hat{V}_U - \varepsilon_{nks}) Q_k u_{nks} = 0$,
/// including $\hat{V}_U |\psi_{nks}\rangle$ in the complement residual $r^{\mathrm{comp}}$ drives
/// $\chi^\dagger r^{\mathrm{comp}} \to 0$, which is sufficient for exact first-order skew-Hermitian
/// gauge cancellation $2\operatorname{Re}\langle \iota_{\mathrm{comp}}\chi \Omega_{\mathrm{gauge}} u^{\mathrm{AO}} | r \rangle = 0$.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PulayStressGaugeDiagnostic {
    /// Maximum Euclidean norm $\max_{n : f_n > 0} \|\chi^\dagger r_n^{\mathrm{comp}}\|_2$.
    pub max_chi_dag_r_comp_norm: f64,
    /// Occupation-weighted RMS norm across occupied bands.
    pub rms_chi_dag_r_comp_norm: f64,
}

/// Evaluate the exact frozen-Miller analytic mixed-basis Pulay stress tensor at a single
/// Bloch wavevector $\mathbf{k}$, in tensile-positive $\mathrm{Ha}/\mathrm{Bohr}^3$.
///
/// Under strain $A(\varepsilon) = (I + \varepsilon) A$ at fixed fractional coordinates and
/// fixed Miller sets $\mathcal{G}_{\mathrm{PW}}, \mathcal{G}_{\mathrm{comp}}$,
/// $\partial \tilde{\Phi} / \partial \varepsilon_{\alpha\beta} = -\frac{1}{2}\delta_{\alpha\beta}\tilde{\Phi} - \operatorname{diag}(q_\alpha) D^\beta$.
/// The uniform $-\frac{1}{2}\delta_{\alpha\beta}\tilde{\Phi}$ volume-prefactor derivative cancels
/// identically in both the raw Pulay term (since $\chi^\dagger r_{\mathrm{comp}} = 0$) and the
/// Daleckii–Krein truncation correction (since kept and dropped Gram eigenvectors are orthogonal),
/// leaving:
///
/// $$\sigma_{\alpha\beta}^{\mathrm{Pulay}} = \frac{1}{\Omega}\bigl[-2 w_{\mathbf{k}} \sum_n f_n \operatorname{Re}\langle \operatorname{diag}(q_\alpha) D^\beta d_{\mathrm{raw},n},\, r_{\mathrm{comp},n}\rangle + 2 \operatorname{Re}\sum_{a \in \mathrm{kept},\, b \in \mathrm{drop}} C_{ab}\, (v_a^\dagger \tilde{S}'_{\alpha\beta} v_b)\bigr].$$
#[allow(clippy::too_many_arguments)]
pub fn pulay_stress_at_k(
    space: &MixedBasisSpace,
    ham_aug: &Hamiltonian,
    cell: &Cell,
    atoms: &[Atom],
    species: &[MixedBasisSpecies<'_>],
    config: &MixedBasisConfig,
    u_mixed: &ComplexMatrix,
    eigenvalues: &[f64],
    occupations: &[f64],
    weight_k: f64,
) -> Result<[[f64; 3]; 3], MixedBasisError> {
    pulay_stress_at_k_with_extra_v_psi(
        space,
        ham_aug,
        None,
        cell,
        atoms,
        species,
        config,
        u_mixed,
        eigenvalues,
        occupations,
        weight_k,
    )
    .map(|(stress, _)| stress)
}

/// Evaluate the exact frozen-Miller analytic mixed-basis Pulay stress tensor at a single
/// Bloch wavevector $\mathbf{k}$, optionally adding an augmentation-space potential action
/// `extra_v_psi_aug` (e.g., $\hat{V}_U(\mathbf{k}) |\psi_{nks}\rangle$ for DFT+U, #200 §3.3)
/// into the complement residual $r_{\mathrm{comp}} = [(\hat{H}_{\mathrm{aug}} + \hat{V}_{\mathrm{extra}} - \varepsilon)\psi_{\mathrm{aug}}]^{\mathrm{comp}}$,
/// and returning the $\chi^\dagger r_{\mathrm{comp}}$ gauge-stationarity diagnostic.
#[allow(clippy::too_many_arguments)]
pub fn pulay_stress_at_k_with_extra_v_psi(
    space: &MixedBasisSpace,
    ham_aug: &Hamiltonian,
    extra_v_psi_aug: Option<&ComplexMatrix>,
    cell: &Cell,
    atoms: &[Atom],
    species: &[MixedBasisSpecies<'_>],
    config: &MixedBasisConfig,
    u_mixed: &ComplexMatrix,
    eigenvalues: &[f64],
    occupations: &[f64],
    weight_k: f64,
) -> Result<([[f64; 3]; 3], PulayStressGaugeDiagnostic), MixedBasisError> {
    let nb = u_mixed.cols();
    if u_mixed.rows() != space.n_mixed()
        || eigenvalues.len() != nb
        || occupations.len() != nb
        || ham_aug.dimension() != space.n_aug()
        || atoms.len() != space.n_atoms
    {
        return Err(MixedBasisError::Shape(format!(
            "pulay_stress_at_k shape mismatch: u={}x{}, n_mixed={}, evals={}, occ={}, ham={}/{}, atoms={}/{}",
            u_mixed.rows(),
            nb,
            space.n_mixed(),
            eigenvalues.len(),
            occupations.len(),
            ham_aug.dimension(),
            space.n_aug(),
            atoms.len(),
            space.n_atoms,
        )));
    }
    if let Some(extra) = extra_v_psi_aug {
        if extra.rows() != space.n_aug() || extra.cols() != nb {
            return Err(MixedBasisError::Shape(format!(
                "pulay_stress_at_k_with_extra_v_psi extra_v_psi_aug shape mismatch: {}x{} != {}x{}",
                extra.rows(),
                extra.cols(),
                space.n_aug(),
                nb,
            )));
        }
        if extra
            .as_slice()
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(MixedBasisError::NonFinite(
                "pulay_stress_at_k_with_extra_v_psi received non-finite extra_v_psi_aug".into(),
            ));
        }
    }
    let volume = cell.volume_bohr3();
    if !volume.is_finite()
        || volume <= 0.0
        || !weight_k.is_finite()
        || weight_k < 0.0
        || eigenvalues.iter().any(|x| !x.is_finite())
        || occupations.iter().any(|x| !x.is_finite() || *x < 0.0)
    {
        return Err(MixedBasisError::NonFinite(
            "pulay_stress_at_k received invalid volume, weight, eigenvalue, or occupation".into(),
        ));
    }

    let mut stress = [[0.0_f64; 3]; 3];
    if space.n_ao_raw == 0 || space.comp_to_aug.is_empty() || nb == 0 {
        return Ok((stress, PulayStressGaugeDiagnostic::default()));
    }

    let dropped_active = validate_pulay_truncation(space, config.truncation_force_policy)?;

    if space.n_ao_kept == 0 {
        return Ok((stress, PulayStressGaugeDiagnostic::default()));
    }

    // Lift and apply H_aug ONCE to obtain the complement residual
    // r_comp = [(H_aug + V_extra - eps) psi_aug]^comp.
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
        let extra_col = extra_v_psi_aug.map(|m| m.column(n));
        let r_col = r_comp.column_mut(n);
        for (ic, &iaug) in space.comp_to_aug.iter().enumerate() {
            let extra = extra_col.map_or(Complex64::default(), |col| col[iaug]);
            r_col[ic] = h_col[iaug] + extra - eps * psi_col[iaug];
        }
    }

    // §3.3 gauge-stationarity diagnostic: ||chi^dag r^comp||_2 over occupied bands.
    let chi_r = gemm(&space.chi, MatrixOp::Adjoint, &r_comp, MatrixOp::Identity)?;
    let mut max_chi_dag_r_comp_norm = 0.0_f64;
    let mut occ_sum = 0.0_f64;
    let mut weighted_sq = 0.0_f64;
    for (n, &f_n) in occupations.iter().enumerate() {
        if f_n == 0.0 {
            continue;
        }
        let norm_sq: f64 = chi_r.column(n).iter().map(|z| z.norm_sqr()).sum();
        let norm = norm_sq.sqrt();
        if norm > max_chi_dag_r_comp_norm {
            max_chi_dag_r_comp_norm = norm;
        }
        occ_sum += f_n;
        weighted_sq += f_n * norm_sq;
    }
    let gauge = PulayStressGaugeDiagnostic {
        max_chi_dag_r_comp_norm,
        rms_chi_dag_r_comp_norm: if occ_sum > 0.0 {
            (weighted_sq / occ_sum).sqrt()
        } else {
            0.0
        },
    };

    // Extract AO coordinates u_ao (n_ao_kept × nb) and raw AO coordinates d_raw = x_orth * u_ao.
    let mut u_ao = ComplexMatrix::zeros(space.n_ao_kept, nb)?;
    for n in 0..nb {
        u_ao.column_mut(n)
            .copy_from_slice(&u_mixed.column(n)[space.n_pw..]);
    }
    let d_raw = gemm(&space.x_orth, MatrixOp::Identity, &u_ao, MatrixOp::Identity)?;

    let species_channels = build_species_channels(species, config)?;
    let d_phi =
        assemble_atomic_momentum_gradients(cell, &space.comp_momenta, atoms, &species_channels)?;
    if d_phi[0].cols() != space.n_ao_raw {
        return Err(MixedBasisError::Shape(format!(
            "pulay_stress_at_k AO column count mismatch: assembled {} != space {}",
            d_phi[0].cols(),
            space.n_ao_raw,
        )));
    }

    // Raw Pulay stress:
    // sigma_{a,b}^{Pulay,raw} = -(2 / V) * w_k * sum_n f_n sum_ic q_{ic,a} Re[(D^b d_raw)_{ic,n}^* r_comp_{ic,n}].
    for beta in 0..3 {
        let dr = gemm(&d_phi[beta], MatrixOp::Identity, &d_raw, MatrixOp::Identity)?;
        for (n, &f_n) in occupations.iter().enumerate() {
            if f_n == 0.0 {
                continue;
            }
            let pref = -2.0 * weight_k * f_n / volume;
            let dr_col = dr.column(n);
            let r_col = r_comp.column(n);
            for ic in 0..n_comp {
                let re_prod = dr_col[ic].re * r_col[ic].re + dr_col[ic].im * r_col[ic].im;
                let q = space.comp_momenta[ic];
                stress[0][beta] += pref * q[0] * re_prod;
                stress[1][beta] += pref * q[1] * re_prod;
                stress[2][beta] += pref * q[2] * re_prod;
            }
        }
    }

    // Exact Daleckii-Krein projector-derivative correction when non-null modes were truncated.
    if !dropped_active.is_empty() {
        let d_can = gemm(&space.w_chi, MatrixOp::Identity, &u_ao, MatrixOp::Identity)?;
        let n_drop = dropped_active.len();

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

        let mut v_kept = ComplexMatrix::zeros(space.n_ao_raw, space.n_ao_kept)?;
        for (ja, &a) in space.kept_indices.iter().enumerate() {
            v_kept.column_mut(ja).copy_from_slice(space.v_all.column(a));
        }
        let psi_kept = gemm(
            &space.phi_comp,
            MatrixOp::Identity,
            &v_kept,
            MatrixOp::Identity,
        )?;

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

        let mut q_psi_drop = ComplexMatrix::zeros(n_comp, n_drop)?;
        let mut q_d_drop = ComplexMatrix::zeros(n_comp, n_drop)?;
        let two_over_v = 2.0 / volume;
        for beta in 0..3 {
            let d_kept = gemm(
                &d_phi[beta],
                MatrixOp::Identity,
                &v_kept,
                MatrixOp::Identity,
            )?;
            let d_drop = gemm(
                &d_phi[beta],
                MatrixOp::Identity,
                &v_drop,
                MatrixOp::Identity,
            )?;
            for (alpha, stress_row) in stress.iter_mut().enumerate() {
                for jb in 0..n_drop {
                    let src_p = psi_drop.column(jb);
                    let dst_p = q_psi_drop.column_mut(jb);
                    let src_d = d_drop.column(jb);
                    let dst_d = q_d_drop.column_mut(jb);
                    for ic in 0..n_comp {
                        let qa = space.comp_momenta[ic][alpha];
                        dst_p[ic] = src_p[ic] * qa;
                        dst_d[ic] = src_d[ic] * qa;
                    }
                }
                // v_a^† S'_{alpha,beta} v_b = -(d_kept^† diag(q_alpha) psi_drop + psi_kept^† diag(q_alpha) d_drop).
                let t1 = gemm(&d_kept, MatrixOp::Adjoint, &q_psi_drop, MatrixOp::Identity)?;
                let t2 = gemm(&psi_kept, MatrixOp::Adjoint, &q_d_drop, MatrixOp::Identity)?;
                for ja in 0..space.n_ao_kept {
                    for jb in 0..n_drop {
                        let coeff = c_ab[ja * n_drop + jb];
                        if coeff.norm_sqr() == 0.0 {
                            continue;
                        }
                        let va_ds_vb = -(t1[(ja, jb)] + t2[(ja, jb)]);
                        stress_row[beta] += two_over_v * (coeff * va_ds_vb).re;
                    }
                }
            }
        }
    }

    if stress.iter().flatten().any(|v| !v.is_finite())
        || !gauge.max_chi_dag_r_comp_norm.is_finite()
        || !gauge.rms_chi_dag_r_comp_norm.is_finite()
    {
        return Err(MixedBasisError::NonFinite(
            "pulay_stress_at_k produced non-finite stress".into(),
        ));
    }
    Ok((stress, gauge))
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
        synthetic_upf_with_rab_scale(z, rc, with_wfc, None)
    }

    fn synthetic_upf_with_rab_scale(
        z: f64,
        rc: f64,
        with_wfc: bool,
        rab_override: Option<(usize, f64)>,
    ) -> Pseudopotential {
        let points = 241usize;
        let end = 12.0;
        let r0 = 0.015;
        let dx = (1.0_f64 + end / r0).ln() / (points - 1) as f64;
        let r: Vec<f64> = (0..points).map(|i| r0 * (i as f64 * dx).exp_m1()).collect();
        let mut rab: Vec<f64> = r.iter().map(|&rv| dx * (rv + r0)).collect();
        if let Some((idx, scale)) = rab_override {
            rab[idx] *= scale;
        }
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

    #[test]
    fn block_decomposed_operator_matches_aug_reference_to_machine_precision() {
        let cell =
            Cell::from_user_rows_bohr([[7.4, 0.35, 0.0], [0.2, 7.7, 0.25], [0.0, 0.15, 7.9]])
                .unwrap();
        let pp = synthetic_upf(2.0, 0.7, true);
        let atoms = vec![
            Atom::new("Xx", [0.18, 0.27, 0.31]),
            Atom::new("Xx", [0.52, 0.49, 0.63]),
        ];
        let mb_species = [MixedBasisSpecies {
            label: "Xx",
            potential: &pp,
        }];
        let positions: Vec<[f64; 3]> = atoms
            .iter()
            .map(|a| cell.fractional_to_cartesian_bohr(a.fractional_position))
            .collect();
        let ham_species = [Species {
            potential: &pp,
            positions_bohr: &positions,
        }];
        let volume = cell.volume_bohr3();

        let ecut_pw = 1.6_f64;
        let ecut_aug = 4.0_f64;
        let density_aug = PlaneWaveBasis::new(&cell, Hartree(4.0 * ecut_aug)).unwrap();
        let grid_den_aug = FftGridSpec::new(&density_aug, &density_aug, None).unwrap();
        let aug_dims = grid_den_aug.dims();
        let density_smooth =
            PlaneWaveBasis::new(&cell, Hartree(4.0 * ecut_pw * (1.0 + 1e-10))).unwrap();
        let grid_den_smooth = FftGridSpec::new(&density_smooth, &density_smooth, None).unwrap();
        let smooth_dims = grid_den_smooth.dims();
        assert_ne!(
            smooth_dims, aug_dims,
            "test must exercise strictly smaller smooth grid"
        );

        let v1 = Array3::from_shape_fn(aug_dims, |(i, j, k)| {
            let x = 2.0 * PI * i as f64 / aug_dims[0] as f64;
            let y = 2.0 * PI * j as f64 / aug_dims[1] as f64;
            let z = 2.0 * PI * k as f64 / aug_dims[2] as f64;
            -0.35 + 0.4 * (x + y).cos() - 0.25 * (2.0 * y - z).sin()
                + 0.18 * (3.0 * x + 2.0 * z).cos()
        });
        let v2 = Array3::from_shape_fn(aug_dims, |(i, j, k)| {
            let x = 2.0 * PI * i as f64 / aug_dims[0] as f64;
            let y = 2.0 * PI * j as f64 / aug_dims[1] as f64;
            let z = 2.0 * PI * k as f64 / aug_dims[2] as f64;
            0.12 - 0.55 * (x - 2.0 * z).cos() + 0.31 * (2.0 * x + y + z).sin()
        });

        let enrichments = [
            AoEnrichmentMode::Pswfc,
            AoEnrichmentMode::PswfcRadialDeriv,
            AoEnrichmentMode::ContractedGaussian(vec![GaussianShellSpec {
                species: "Xx".into(),
                l: 1,
                alpha_bohr_inv2: 1.5,
            }]),
            AoEnrichmentMode::ContractedGaussian(vec![]),
        ];

        for k_frac in [[0.0, 0.0, 0.0], [0.25, -0.15, 0.35]] {
            let basis_pw = PlaneWaveBasis::at_k(&cell, Hartree(ecut_pw), k_frac).unwrap();
            let basis_aug = PlaneWaveBasis::at_k(&cell, Hartree(ecut_aug), k_frac).unwrap();
            let grid_aug = FftGridSpec::new(&basis_aug, &density_aug, Some(aug_dims)).unwrap();
            let grid_pw = FftGridSpec::new(&basis_pw, &density_smooth, Some(smooth_dims)).unwrap();

            for enrichment in &enrichments {
                let cfg = MixedBasisConfig {
                    ecut_aug_ha: ecut_aug,
                    enrichment: enrichment.clone(),
                    dense_solver_max_dim: 0,
                    ..MixedBasisConfig::new(ecut_aug)
                };
                let space =
                    MixedBasisSpace::new(&cell, &basis_pw, &basis_aug, &atoms, &mb_species, &cfg)
                        .unwrap();
                let nl_aug = NonlocalOperator::new(&basis_aug, volume, &ham_species).unwrap();
                let nl_pw = NonlocalOperator::new(&basis_pw, volume, &ham_species).unwrap();
                let ham_aug =
                    Hamiltonian::new_with_grid(&basis_aug, grid_aug.clone(), v1.clone(), nl_aug)
                        .unwrap();
                let ham_pw = Hamiltonian::new_with_grid(
                    &basis_pw,
                    grid_pw.clone(),
                    Array3::zeros(smooth_dims),
                    nl_pw,
                )
                .unwrap();
                let mut mb_ham = MixedBasisHamiltonian::new_block_decomposed(
                    ham_aug,
                    ham_pw,
                    &density_smooth,
                    space,
                    0,
                )
                .unwrap();
                assert!(mb_ham.is_block_decomposed());

                let n = mb_ham.space().n_mixed();
                let nb = 4usize;
                let mut u = ComplexMatrix::zeros(n, nb).unwrap();
                for j in 0..nb {
                    for i in 0..n {
                        let a = ((i * 17 + j * 31 + 5) as f64).sin();
                        let b = ((i * 13 + j * 29 + 7) as f64).cos();
                        u[(i, j)] = Complex64::new(a, b);
                    }
                }

                // 1) Initial potential exactness: ||H_fast U - Q^H H_aug Q U||_max < 1e-13.
                let y_fast = mb_ham.apply_block(&u).unwrap();
                let y_ref = mb_ham.apply_block_aug_reference(&u).unwrap();
                let max_err1 = y_fast
                    .as_slice()
                    .iter()
                    .zip(y_ref.as_slice())
                    .map(|(a, b)| (*a - *b).norm())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_err1 < 1e-13,
                    "k={k_frac:?} enrich={}: initial block-decomposed error {max_err1:e} >= 1e-13",
                    enrichment.label()
                );

                // 2) After set_local_potential(v2): cache refresh exactness < 1e-13.
                mb_ham.set_local_potential(v2.clone()).unwrap();
                let y_fast2 = mb_ham.apply_block(&u).unwrap();
                let y_ref2 = mb_ham.apply_block_aug_reference(&u).unwrap();
                let max_err2 = y_fast2
                    .as_slice()
                    .iter()
                    .zip(y_ref2.as_slice())
                    .map(|(a, b)| (*a - *b).norm())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_err2 < 1e-13,
                    "k={k_frac:?} enrich={}: post-refresh block-decomposed error {max_err2:e} >= 1e-13",
                    enrichment.label()
                );

                // 3) Atomic start + Rayleigh-Ritz + ref_davidson_complex matches dense eigh to < 1e-11 Ha.
                if matches!(enrichment, AoEnrichmentMode::Pswfc) {
                    let h_dense = mb_ham.assemble_dense_hamiltonian().unwrap();
                    let (exact_evals, _) = hermitian_eigh(&h_dense).unwrap();
                    let (start_basis, used_atomic) = mb_ham
                        .space()
                        .build_atomic_start_basis(&cell, &basis_pw, &atoms, &mb_species, nb)
                        .unwrap();
                    assert!(used_atomic);
                    let (u0, hu0, _) = mb_ham.rayleigh_ritz_start(&start_basis, nb).unwrap();
                    let mut opts = RefDavidsonOptions::new(nb, 1e-13, nb);
                    opts.first_step = true;
                    opts.capacity = (4 * nb).min(n);
                    opts.max_iterations = 80;
                    let mut sol = mb_ham
                        .solve_reference_davidson(&u0, Some(&hu0), opts)
                        .unwrap();
                    if !sol.converged.iter().all(|&c| c) {
                        sol = mb_ham
                            .solve_reference_davidson(&sol.eigenvectors, Some(&sol.hx), opts)
                            .unwrap();
                    }
                    assert!(
                        sol.converged.iter().all(|&c| c),
                        "k={k_frac:?}: ref_davidson did not converge: {:?}",
                        sol.converged
                    );
                    for b in 0..nb {
                        let de = (sol.eigenvalues[b] - exact_evals[b]).abs();
                        assert!(
                            de < 1e-11,
                            "k={k_frac:?} band {b}: ref_davidson vs dense diff {de:e} >= 1e-11 (conv={:?}, iters={}, h_cols={}, res={:?}, got={:?}, want={:?})",
                            sol.converged,
                            sol.iterations,
                            sol.h_columns,
                            sol.residuals,
                            sol.eigenvalues,
                            &exact_evals[..nb]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn block_decomposed_multithread_matches_serial_to_machine_precision() {
        let cell =
            Cell::from_user_rows_bohr([[7.2, 0.0, 0.0], [0.0, 7.5, 0.0], [0.0, 0.0, 7.8]]).unwrap();
        let pp = synthetic_upf(2.0, 0.7, true);
        let atoms = vec![
            Atom::new("Xx", [0.2, 0.3, 0.4]),
            Atom::new("Xx", [0.6, 0.5, 0.7]),
        ];
        let mb_species = [MixedBasisSpecies {
            label: "Xx",
            potential: &pp,
        }];
        let positions: Vec<[f64; 3]> = atoms
            .iter()
            .map(|a| cell.fractional_to_cartesian_bohr(a.fractional_position))
            .collect();
        let ham_species = [Species {
            potential: &pp,
            positions_bohr: &positions,
        }];
        let volume = cell.volume_bohr3();

        let ecut_pw = 1.6_f64;
        let ecut_aug = 3.6_f64;
        let basis_pw = PlaneWaveBasis::at_k(&cell, Hartree(ecut_pw), [0.1, 0.2, 0.0]).unwrap();
        let basis_aug = PlaneWaveBasis::at_k(&cell, Hartree(ecut_aug), [0.1, 0.2, 0.0]).unwrap();
        let density_aug = PlaneWaveBasis::new(&cell, Hartree(4.0 * ecut_aug)).unwrap();
        let aug_dims = FftGridSpec::new(&density_aug, &density_aug, None)
            .unwrap()
            .dims();
        let density_smooth =
            PlaneWaveBasis::new(&cell, Hartree(4.0 * ecut_pw * (1.0 + 1e-10))).unwrap();
        let smooth_dims = FftGridSpec::new(&density_smooth, &density_smooth, None)
            .unwrap()
            .dims();
        let grid_aug = FftGridSpec::new(&basis_aug, &density_aug, Some(aug_dims)).unwrap();
        let grid_pw = FftGridSpec::new(&basis_pw, &density_smooth, Some(smooth_dims)).unwrap();
        let v = Array3::from_shape_fn(aug_dims, |(i, j, k)| {
            -0.2 + 0.3 * (i as f64 * 0.5 + j as f64 * 0.3).cos() - 0.15 * (k as f64 * 0.4).sin()
        });
        let cfg = MixedBasisConfig::new(ecut_aug);

        let build = |threads: usize| -> MixedBasisHamiltonian {
            let pool = WorkerPool::new(threads).unwrap();
            let space =
                MixedBasisSpace::new(&cell, &basis_pw, &basis_aug, &atoms, &mb_species, &cfg)
                    .unwrap();
            let nl_aug = NonlocalOperator::new(&basis_aug, volume, &ham_species).unwrap();
            let nl_pw = NonlocalOperator::new(&basis_pw, volume, &ham_species).unwrap();
            let ham_aug =
                Hamiltonian::new_with_grid(&basis_aug, grid_aug.clone(), v.clone(), nl_aug)
                    .unwrap()
                    .with_band_pool(threads, pool.clone())
                    .unwrap();
            let ham_pw = Hamiltonian::new_with_grid(
                &basis_pw,
                grid_pw.clone(),
                Array3::zeros(smooth_dims),
                nl_pw,
            )
            .unwrap()
            .with_band_pool(threads, pool)
            .unwrap();
            MixedBasisHamiltonian::new_block_decomposed(ham_aug, ham_pw, &density_smooth, space, 0)
                .unwrap()
        };

        let h1 = build(1);
        let h4 = build(4);
        let n = h1.space().n_mixed();
        let mut u = ComplexMatrix::zeros(n, 8).unwrap();
        for j in 0..8 {
            for i in 0..n {
                u[(i, j)] = Complex64::new(((i + 3 * j) as f64).sin(), ((2 * i + j) as f64).cos());
            }
        }
        let y1 = h1.apply_block(&u).unwrap();
        let y4 = h4.apply_block(&u).unwrap();
        let max_err = y1
            .as_slice()
            .iter()
            .zip(y4.as_slice())
            .map(|(a, b)| (*a - *b).norm())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-13,
            "1-thread vs 4-thread block_decomposed mismatch {max_err:e} >= 1e-13"
        );
    }

    #[test]
    fn stress_harmonic_matches_upf_real_spherical_harmonic_and_fd() {
        let q = [1.37, -0.83, 2.19];
        let h = 1e-6;
        for l in 0..=3 {
            for m in -(l as isize)..=(l as isize) {
                let (y_s, dy_s) = crate::stress::harmonic(l, m, q);
                let y_u = dft_upf::radial::real_spherical_harmonic(l, m, q).unwrap();
                assert!(
                    (y_s - y_u).abs() < 1e-14,
                    "l={l} m={m} value mismatch: stress={y_s} upf={y_u}"
                );
                for axis in 0..3 {
                    let mut qp = q;
                    let mut qm = q;
                    qp[axis] += h;
                    qm[axis] -= h;
                    let fd = (dft_upf::radial::real_spherical_harmonic(l, m, qp).unwrap()
                        - dft_upf::radial::real_spherical_harmonic(l, m, qm).unwrap())
                        / (2.0 * h);
                    assert!(
                        (dy_s[axis] - fd).abs() < 1e-9,
                        "l={l} m={m} axis={axis} grad mismatch: analytic={} fd={fd}",
                        dy_s[axis]
                    );
                }
            }
        }
    }

    #[test]
    fn radial_channel_eval_with_slope_matches_fd() {
        let pp = synthetic_upf(4.0, 1.4, true);
        let sp = [MixedBasisSpecies {
            label: "X",
            potential: &pp,
        }];
        let h = 1e-6;
        let q = 2.75;
        let configs = [
            MixedBasisConfig::new(4.0),
            MixedBasisConfig {
                enrichment: AoEnrichmentMode::PswfcRadialDeriv,
                ..MixedBasisConfig::new(4.0)
            },
            MixedBasisConfig {
                enrichment: AoEnrichmentMode::ContractedGaussian(vec![
                    GaussianShellSpec {
                        species: "X".into(),
                        l: 0,
                        alpha_bohr_inv2: 0.7,
                    },
                    GaussianShellSpec {
                        species: "X".into(),
                        l: 1,
                        alpha_bohr_inv2: 1.2,
                    },
                    GaussianShellSpec {
                        species: "X".into(),
                        l: 2,
                        alpha_bohr_inv2: 0.9,
                    },
                    GaussianShellSpec {
                        species: "X".into(),
                        l: 3,
                        alpha_bohr_inv2: 1.5,
                    },
                ]),
                ..MixedBasisConfig::new(4.0)
            },
        ];
        for cfg in &configs {
            let map = build_species_channels(&sp, cfg).unwrap();
            for ch in &map["X"] {
                let (val, slope) = ch.eval_with_slope(q).unwrap();
                let val_ref = ch.eval(q).unwrap();
                assert!((val - val_ref).abs() < 1e-14);
                let fd = (ch.eval(q + h).unwrap() - ch.eval(q - h).unwrap()) / (2.0 * h);
                let err = (slope - fd).abs();
                assert!(
                    err < 1e-7 * (1.0 + fd.abs()),
                    "slope mismatch for l={}: analytic={slope} fd={fd} err={err:e}",
                    ch.l()
                );
            }
        }
    }

    fn strain_cell(cell: &Cell, alpha: usize, beta: usize, eps: f64) -> Cell {
        let a = cell.lattice_columns_bohr();
        let mut strained = a;
        for col in 0..3 {
            strained[alpha][col] += eps * a[beta][col];
        }
        Cell::from_matrix_columns_bohr(strained).unwrap()
    }

    #[allow(clippy::too_many_arguments)]
    fn frozen_potential_band_sum_at_strain(
        ref_cell: &Cell,
        cell: &Cell,
        atoms: &[Atom],
        pp: &Pseudopotential,
        k_frac: [f64; 3],
        ecut_pw: f64,
        cfg: &MixedBasisConfig,
        v_fixed: &Array3<f64>,
        dims: [usize; 3],
        occupations: &[f64],
    ) -> (
        f64,
        MixedBasisSpace,
        PlaneWaveBasis,
        Hamiltonian,
        MixedBasisEigenSolve,
    ) {
        let basis_pw = PlaneWaveBasis::at_k(ref_cell, Hartree(ecut_pw), k_frac)
            .unwrap()
            .in_cell_with_frozen_density(cell, ref_cell)
            .unwrap();
        let basis_aug = PlaneWaveBasis::at_k(ref_cell, Hartree(cfg.ecut_aug_ha), k_frac)
            .unwrap()
            .in_cell_with_frozen_density(cell, ref_cell)
            .unwrap();
        let density_aug = PlaneWaveBasis::new(ref_cell, Hartree(4.0 * cfg.ecut_aug_ha))
            .unwrap()
            .in_cell_with_frozen_density(cell, ref_cell)
            .unwrap();
        let grid_aug = FftGridSpec::new(&basis_aug, &density_aug, Some(dims)).unwrap();
        let mb_species = [MixedBasisSpecies {
            label: "X",
            potential: pp,
        }];
        let space =
            MixedBasisSpace::new(cell, &basis_pw, &basis_aug, atoms, &mb_species, cfg).unwrap();
        let positions: Vec<[f64; 3]> = atoms
            .iter()
            .map(|a| {
                cell.fractional_to_cartesian_bohr(a.fractional_position.map(|x| x.rem_euclid(1.0)))
            })
            .collect();
        let ham_species = [Species {
            potential: pp,
            positions_bohr: &positions,
        }];
        let nl = NonlocalOperator::new(&basis_aug, cell.volume_bohr3(), &ham_species).unwrap();
        let ham_aug =
            Hamiltonian::new_with_grid(&basis_aug, grid_aug, v_fixed.clone(), nl).unwrap();
        let nb = occupations.len();
        let mb_ham = MixedBasisHamiltonian::new(ham_aug, space.clone(), usize::MAX).unwrap();
        let solve = mb_ham.solve_eigenpairs(nb, 1e-12, 200, None).unwrap();
        let e_band: f64 = solve
            .eigenvalues
            .iter()
            .zip(occupations)
            .map(|(&e, &f)| e * f)
            .sum();
        // Rebuild a clean ham_aug for residual evaluation.
        let grid_aug2 = FftGridSpec::new(&basis_aug, &density_aug, Some(dims)).unwrap();
        let nl2 = NonlocalOperator::new(&basis_aug, cell.volume_bohr3(), &ham_species).unwrap();
        let ham_aug2 =
            Hamiltonian::new_with_grid(&basis_aug, grid_aug2, v_fixed.clone(), nl2).unwrap();
        (e_band, space, basis_aug, ham_aug2, solve)
    }

    #[test]
    fn pulay_stress_matches_frozen_potential_fd_all_enrichments() {
        // Skewed triclinic cell + off-high-symmetry atoms + non-Gamma k-point.
        let cell =
            Cell::from_user_rows_bohr([[5.8, 0.45, -0.25], [0.30, 6.2, 0.40], [-0.20, 0.35, 5.5]])
                .unwrap();
        let atoms = [
            Atom::new("X", [0.13, 0.27, 0.19]),
            Atom::new("X", [0.61, 0.58, 0.72]),
        ];
        let pp = synthetic_upf(4.0, 1.35, true);
        let k_frac = [0.15, -0.22, 0.31];
        let ecut_pw = 1.6;
        let ecut_aug = 3.2;
        let density_aug = PlaneWaveBasis::new(&cell, Hartree(4.0 * ecut_aug)).unwrap();
        let dims = FftGridSpec::new(&density_aug, &density_aug, None)
            .unwrap()
            .dims();
        let v_fixed = Array3::from_shape_fn(dims, |(i, j, k)| {
            -0.35 + 0.42 * (i as f64 * 0.41 + j as f64 * 0.29).cos()
                - 0.27 * (k as f64 * 0.53 - i as f64 * 0.17).sin()
        });
        let occupations = [2.0, 1.4, 0.6];
        let weight_k = 1.0;
        let eps = 1e-5;

        let configs = [
            ("pswfc", MixedBasisConfig::new(ecut_aug)),
            (
                "pswfc_radial_deriv",
                MixedBasisConfig {
                    enrichment: AoEnrichmentMode::PswfcRadialDeriv,
                    ..MixedBasisConfig::new(ecut_aug)
                },
            ),
            (
                "contracted_gaussian",
                MixedBasisConfig {
                    enrichment: AoEnrichmentMode::ContractedGaussian(vec![
                        GaussianShellSpec {
                            species: "X".into(),
                            l: 0,
                            alpha_bohr_inv2: 0.65,
                        },
                        GaussianShellSpec {
                            species: "X".into(),
                            l: 1,
                            alpha_bohr_inv2: 1.05,
                        },
                        GaussianShellSpec {
                            species: "X".into(),
                            l: 2,
                            alpha_bohr_inv2: 0.85,
                        },
                    ]),
                    ..MixedBasisConfig::new(ecut_aug)
                },
            ),
        ];

        let positions: Vec<[f64; 3]> = atoms
            .iter()
            .map(|a| cell.fractional_to_cartesian_bohr(a.fractional_position))
            .collect();
        let ham_species = [Species {
            potential: &pp,
            positions_bohr: &positions,
        }];
        let mb_species = [MixedBasisSpecies {
            label: "X",
            potential: &pp,
        }];
        let vol = cell.volume_bohr3();

        for (label, cfg) in &configs {
            let (_, space, basis_aug, ham_aug, solve) = frozen_potential_band_sum_at_strain(
                &cell,
                &cell,
                &atoms,
                &pp,
                k_frac,
                ecut_pw,
                cfg,
                &v_fixed,
                dims,
                &occupations,
            );
            assert!(space.n_ao_kept() > 0, "{label} should retain AO modes");
            assert_eq!(
                space.dropped_indices().len(),
                0,
                "{label} should be full rank"
            );

            let psi_aug = space.lift_block(&solve.eigenvectors).unwrap();
            let cols: Vec<&[Complex64]> =
                (0..occupations.len()).map(|b| psi_aug.column(b)).collect();
            let s_kin = crate::kinetic::stress(&basis_aug, &cols, &occupations, vol).unwrap();
            let (_, s_nl) = crate::stress::nonlocal_k_derivatives(
                &basis_aug,
                vol,
                &ham_species,
                &[None],
                &psi_aug,
                &occupations,
                true,
            )
            .unwrap();
            let s_pulay = pulay_stress_at_k(
                &space,
                &ham_aug,
                &cell,
                &atoms,
                &mb_species,
                cfg,
                &solve.eigenvectors,
                &solve.eigenvalues,
                &occupations,
                weight_k,
            )
            .unwrap();

            let pulay_norm = s_pulay.iter().flatten().map(|v| v * v).sum::<f64>().sqrt();
            assert!(
                pulay_norm > 1e-5,
                "{label}: expected non-trivial Pulay stress, got {pulay_norm:e}"
            );

            // Check rotational invariance (antisymmetric part of total band stress vanishes).
            let mut total = [[0.0; 3]; 3];
            for a in 0..3 {
                for b in 0..3 {
                    total[a][b] = s_kin[a][b] + s_nl[a][b] + s_pulay[a][b];
                }
            }
            for (a, row) in total.iter().enumerate() {
                for (b, &tab) in row.iter().enumerate().skip(a + 1) {
                    let asym = 0.5 * (tab - total[b][a]).abs();
                    assert!(
                        asym < 1e-12,
                        "{label}: antisymmetric defect ({a},{b}) = {asym:e}"
                    );
                }
            }

            // Central FD across all 9 strain components.
            for a in 0..3 {
                for b in 0..3 {
                    let cp = strain_cell(&cell, a, b, eps);
                    let cm = strain_cell(&cell, a, b, -eps);
                    let ep = frozen_potential_band_sum_at_strain(
                        &cell,
                        &cp,
                        &atoms,
                        &pp,
                        k_frac,
                        ecut_pw,
                        cfg,
                        &v_fixed,
                        dims,
                        &occupations,
                    )
                    .0;
                    let em = frozen_potential_band_sum_at_strain(
                        &cell,
                        &cm,
                        &atoms,
                        &pp,
                        k_frac,
                        ecut_pw,
                        cfg,
                        &v_fixed,
                        dims,
                        &occupations,
                    )
                    .0;
                    let fd = (ep - em) / (2.0 * eps * vol);
                    let err = (total[a][b] - fd).abs();
                    assert!(
                        err < 1e-8,
                        "{label} ({a},{b}): analytic={} fd={fd} err={err:e} (pulay={})",
                        total[a][b],
                        s_pulay[a][b]
                    );
                }
            }
        }
    }

    #[test]
    fn pulay_stress_daleckii_krein_matches_fd_and_fail_closed_rejects() {
        let cell =
            Cell::from_user_rows_bohr([[5.8, 0.45, -0.25], [0.30, 6.2, 0.40], [-0.20, 0.35, 5.5]])
                .unwrap();
        let atoms = [
            Atom::new("X", [0.13, 0.27, 0.19]),
            Atom::new("X", [0.61, 0.58, 0.72]),
        ];
        let pp = synthetic_upf(4.0, 1.35, true);
        let k_frac = [0.15, -0.22, 0.31];
        let ecut_pw = 1.6;
        let ecut_aug = 3.2;
        let density_aug = PlaneWaveBasis::new(&cell, Hartree(4.0 * ecut_aug)).unwrap();
        let dims = FftGridSpec::new(&density_aug, &density_aug, None)
            .unwrap()
            .dims();
        let v_fixed = Array3::from_shape_fn(dims, |(i, j, k)| {
            -0.35 + 0.42 * (i as f64 * 0.41 + j as f64 * 0.29).cos()
                - 0.27 * (k as f64 * 0.53 - i as f64 * 0.17).sin()
        });
        let occupations = [2.0, 1.5];
        let eps = 1e-5;

        // First find a clean spectral gap in PswfcRadialDeriv so truncation drops >= 1 non-null mode.
        let probe_cfg = MixedBasisConfig {
            enrichment: AoEnrichmentMode::PswfcRadialDeriv,
            overlap_threshold: 1e-12,
            ..MixedBasisConfig::new(ecut_aug)
        };
        let (_, probe_space, _, _, _) = frozen_potential_band_sum_at_strain(
            &cell,
            &cell,
            &atoms,
            &pp,
            k_frac,
            ecut_pw,
            &probe_cfg,
            &v_fixed,
            dims,
            &occupations,
        );
        // Pick threshold midway between the 2nd and 3rd smallest Gram eigenvalues.
        let eigs = &probe_space.eigs_all;
        assert!(eigs.len() >= 4, "need >= 4 AO modes for truncation test");
        let split = (1..eigs.len() - 1)
            .max_by(|&i, &j| {
                let gi = (eigs[i] - eigs[i - 1]) / eigs[i].max(1e-16);
                let gj = (eigs[j] - eigs[j - 1]) / eigs[j].max(1e-16);
                gi.partial_cmp(&gj).unwrap()
            })
            .unwrap();
        let thresh = 0.5 * (eigs[split - 1] + eigs[split]);

        let cfg_fail = MixedBasisConfig {
            enrichment: AoEnrichmentMode::PswfcRadialDeriv,
            overlap_threshold: thresh,
            truncation_force_policy: TruncationForcePolicy::FailClosed,
            ..MixedBasisConfig::new(ecut_aug)
        };
        let cfg_dk = MixedBasisConfig {
            truncation_force_policy: TruncationForcePolicy::ExactDaleckiiKrein,
            ..cfg_fail.clone()
        };

        let (_, space, basis_aug, ham_aug, solve) = frozen_potential_band_sum_at_strain(
            &cell,
            &cell,
            &atoms,
            &pp,
            k_frac,
            ecut_pw,
            &cfg_dk,
            &v_fixed,
            dims,
            &occupations,
        );
        assert!(!space.dropped_indices().is_empty());
        assert!(space.n_ao_kept() >= 1);

        let mb_species = [MixedBasisSpecies {
            label: "X",
            potential: &pp,
        }];
        let err = pulay_stress_at_k(
            &space,
            &ham_aug,
            &cell,
            &atoms,
            &mb_species,
            &cfg_fail,
            &solve.eigenvectors,
            &solve.eigenvalues,
            &occupations,
            1.0,
        )
        .expect_err("FailClosed must reject truncated Pulay stress");
        assert!(matches!(
            err,
            MixedBasisError::TruncatedBasisForcesRejected { .. }
        ));

        let positions: Vec<[f64; 3]> = atoms
            .iter()
            .map(|a| cell.fractional_to_cartesian_bohr(a.fractional_position))
            .collect();
        let ham_species = [Species {
            potential: &pp,
            positions_bohr: &positions,
        }];
        let vol = cell.volume_bohr3();
        let psi_aug = space.lift_block(&solve.eigenvectors).unwrap();
        let cols: Vec<&[Complex64]> = (0..occupations.len()).map(|b| psi_aug.column(b)).collect();
        let s_kin = crate::kinetic::stress(&basis_aug, &cols, &occupations, vol).unwrap();
        let (_, s_nl) = crate::stress::nonlocal_k_derivatives(
            &basis_aug,
            vol,
            &ham_species,
            &[None],
            &psi_aug,
            &occupations,
            true,
        )
        .unwrap();
        let s_pulay = pulay_stress_at_k(
            &space,
            &ham_aug,
            &cell,
            &atoms,
            &mb_species,
            &cfg_dk,
            &solve.eigenvectors,
            &solve.eigenvalues,
            &occupations,
            1.0,
        )
        .unwrap();

        for (a, b) in [(0, 0), (1, 1), (0, 1), (2, 0)] {
            let total = s_kin[a][b] + s_nl[a][b] + s_pulay[a][b];
            let cp = strain_cell(&cell, a, b, eps);
            let cm = strain_cell(&cell, a, b, -eps);
            let ep = frozen_potential_band_sum_at_strain(
                &cell,
                &cp,
                &atoms,
                &pp,
                k_frac,
                ecut_pw,
                &cfg_dk,
                &v_fixed,
                dims,
                &occupations,
            )
            .0;
            let em = frozen_potential_band_sum_at_strain(
                &cell,
                &cm,
                &atoms,
                &pp,
                k_frac,
                ecut_pw,
                &cfg_dk,
                &v_fixed,
                dims,
                &occupations,
            )
            .0;
            let fd = (ep - em) / (2.0 * eps * vol);
            let diff = (total - fd).abs();
            assert!(
                diff < 1e-7,
                "Daleckii-Krein stress ({a},{b}): analytic={total} fd={fd} diff={diff:e}"
            );
        }
    }

    #[test]
    fn atomic_start_phi_comp_reuse_is_bit_identical_and_strictly_gated() {
        let cell =
            Cell::from_matrix_columns_bohr([[7.5, 0.2, 0.0], [0.1, 7.2, 0.0], [0.0, 0.0, 7.8]])
                .unwrap();
        let atoms = vec![
            Atom::new("X", [0.13, 0.24, 0.35]),
            Atom::new("X", [0.61, 0.42, 0.71]),
        ];
        let pp = synthetic_upf(2.0, 0.75, true);
        let mb_species = vec![MixedBasisSpecies {
            label: "X",
            potential: &pp,
        }];
        let k_frac = [0.125, -0.25, 0.375];
        let basis_pw = PlaneWaveBasis::at_k(&cell, Hartree(2.0), k_frac).unwrap();
        let basis_aug = PlaneWaveBasis::at_k(&cell, Hartree(3.5), k_frac).unwrap();

        // 1. Unfiltered Pswfc: reuse enabled and bit-identical on both serial and 2-rank MPI.
        let cfg_pswfc = MixedBasisConfig::new(3.5);
        let space = MixedBasisSpace::new(
            &cell,
            &basis_pw,
            &basis_aug,
            &atoms,
            &mb_species,
            &cfg_pswfc,
        )
        .unwrap();
        assert!(space.phi_comp_start_key.is_some());
        assert!(space.can_reuse_phi_comp_for_atomic_start(
            &cell,
            &atoms,
            &mb_species,
            space.n_ao_raw(),
            false,
        ));
        let (reused, ok_r) = space
            .build_atomic_start_basis_distributed_inner(
                &SerialLocal,
                &cell,
                &basis_pw,
                &atoms,
                &mb_species,
                6,
                true,
                None,
            )
            .unwrap();
        let (fresh, ok_f) = space
            .build_atomic_start_basis_distributed_inner(
                &SerialLocal,
                &cell,
                &basis_pw,
                &atoms,
                &mb_species,
                6,
                false,
                None,
            )
            .unwrap();
        assert_eq!(ok_r, ok_f);
        assert_eq!(reused.rows(), fresh.rows());
        assert_eq!(reused.cols(), fresh.cols());
        for (a, b) in reused.as_slice().iter().zip(fresh.as_slice()) {
            assert_eq!(a.re.to_bits(), b.re.to_bits());
            assert_eq!(a.im.to_bits(), b.im.to_bits());
        }

        // Cross-k radial cache must match direct quadrature to < 1e-13 on both phi_comp and start_basis.
        let q_max = (2.0 * 3.5_f64).sqrt() * 1.02;
        let cache =
            MixedBasisRadialCache::build_distributed(&SerialLocal, &mb_species, q_max).unwrap();
        let sp_cached = MixedBasisSpace::new_distributed_with_radial_cache(
            &SerialLocal,
            &cell,
            &basis_pw,
            &basis_aug,
            &atoms,
            &mb_species,
            &cfg_pswfc,
            Some(&cache),
        )
        .unwrap();
        let max_phi_diff = sp_cached
            .phi_comp()
            .as_slice()
            .iter()
            .zip(space.phi_comp().as_slice())
            .map(|(a, b)| (*a - *b).norm())
            .fold(0.0_f64, f64::max);
        assert!(
            max_phi_diff < 1e-13,
            "radial cache phi_comp mismatch: {max_phi_diff:e}"
        );
        // Mixing cached/uncached provenance must refuse reuse.
        assert!(!sp_cached.can_reuse_phi_comp_for_atomic_start(
            &cell,
            &atoms,
            &mb_species,
            sp_cached.n_ao_raw(),
            false,
        ));
        assert!(sp_cached.can_reuse_phi_comp_for_atomic_start(
            &cell,
            &atoms,
            &mb_species,
            sp_cached.n_ao_raw(),
            true,
        ));

        // Simulated 2-rank MPI must also be bit-identical to serial & non-reused.
        dft_mpi::simulate(2, |comm| {
            let sp_mpi = MixedBasisSpace::new_distributed(
                comm,
                &cell,
                &basis_pw,
                &basis_aug,
                &atoms,
                &mb_species,
                &cfg_pswfc,
            )
            .unwrap();
            let (m_reused, _) = sp_mpi
                .build_atomic_start_basis_distributed_inner(
                    comm,
                    &cell,
                    &basis_pw,
                    &atoms,
                    &mb_species,
                    6,
                    true,
                    None,
                )
                .unwrap();
            let (m_fresh, _) = sp_mpi
                .build_atomic_start_basis_distributed_inner(
                    comm,
                    &cell,
                    &basis_pw,
                    &atoms,
                    &mb_species,
                    6,
                    false,
                    None,
                )
                .unwrap();
            for (a, b) in m_reused.as_slice().iter().zip(m_fresh.as_slice()) {
                assert_eq!(a.re.to_bits(), b.re.to_bits());
                assert_eq!(a.im.to_bits(), b.im.to_bits());
            }
            let cache_mpi =
                MixedBasisRadialCache::build_distributed(comm, &mb_species, q_max).unwrap();
            let sp_mpi_cached = MixedBasisSpace::new_distributed_with_radial_cache(
                comm,
                &cell,
                &basis_pw,
                &basis_aug,
                &atoms,
                &mb_species,
                &cfg_pswfc,
                Some(&cache_mpi),
            )
            .unwrap();
            for (a, b) in sp_mpi_cached
                .phi_comp()
                .as_slice()
                .iter()
                .zip(sp_cached.phi_comp().as_slice())
            {
                assert_eq!(a.re.to_bits(), b.re.to_bits());
                assert_eq!(a.im.to_bits(), b.im.to_bits());
            }
        });

        // 2. Mismatched atoms must refuse reuse.
        let shifted_atoms = vec![
            Atom::new("X", [0.14, 0.24, 0.35]),
            Atom::new("X", [0.61, 0.42, 0.71]),
        ];
        assert!(!space.can_reuse_phi_comp_for_atomic_start(
            &cell,
            &shifted_atoms,
            &mb_species,
            space.n_ao_raw(),
            false,
        ));

        // 3. PswfcRadialDeriv, ContractedGaussian, and species_filter must disable reuse.
        let cfg_deriv = MixedBasisConfig {
            enrichment: AoEnrichmentMode::PswfcRadialDeriv,
            ..MixedBasisConfig::new(3.5)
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
        assert!(sp_deriv.phi_comp_start_key.is_none());

        let cfg_gauss = MixedBasisConfig {
            enrichment: AoEnrichmentMode::ContractedGaussian(vec![GaussianShellSpec {
                species: "X".into(),
                l: 0,
                alpha_bohr_inv2: 0.8,
            }]),
            ..MixedBasisConfig::new(3.5)
        };
        let sp_gauss = MixedBasisSpace::new(
            &cell,
            &basis_pw,
            &basis_aug,
            &atoms,
            &mb_species,
            &cfg_gauss,
        )
        .unwrap();
        assert!(sp_gauss.phi_comp_start_key.is_none());

        let cfg_filt = MixedBasisConfig {
            species_filter: Some(vec!["X".into()]),
            ..MixedBasisConfig::new(3.5)
        };
        let sp_filt =
            MixedBasisSpace::new(&cell, &basis_pw, &basis_aug, &atoms, &mb_species, &cfg_filt)
                .unwrap();
        assert!(sp_filt.phi_comp_start_key.is_none());
    }

    #[test]
    fn phi_comp_reuse_rejects_mutated_pp_rab_and_matches_direct_quadrature() {
        let cell =
            Cell::from_user_rows_bohr([[7.2, 0.3, 0.0], [0.2, 6.8, -0.15], [0.0, 0.25, 7.5]])
                .unwrap();
        let atoms = vec![
            Atom::new("X", [0.13, 0.24, 0.35]),
            Atom::new("X", [0.61, 0.42, 0.71]),
        ];
        // Identical species, coordinates, PP_R, and PP_PSWFC; only ONE positive PP_RAB entry differs.
        let rab_idx = 110usize;
        let upf_orig = synthetic_upf(4.0, 1.0, true);
        let upf_rab_mut = synthetic_upf_with_rab_scale(4.0, 1.0, true, Some((rab_idx, 2.5)));

        assert_eq!(upf_orig.mesh().r(), upf_rab_mut.mesh().r());
        assert_eq!(
            upf_orig.atomic_wavefunctions().unwrap().len(),
            upf_rab_mut.atomic_wavefunctions().unwrap().len()
        );
        for (a, b) in upf_orig
            .atomic_wavefunctions()
            .unwrap()
            .iter()
            .zip(upf_rab_mut.atomic_wavefunctions().unwrap())
        {
            assert_eq!(a.l, b.l);
            assert_eq!(a.radial_times_r, b.radial_times_r);
        }
        let rab_diffs: Vec<usize> = upf_orig
            .mesh()
            .rab()
            .iter()
            .zip(upf_rab_mut.mesh().rab())
            .enumerate()
            .filter_map(|(i, (&a, &b))| (a.to_bits() != b.to_bits()).then_some(i))
            .collect();
        assert_eq!(rab_diffs, vec![rab_idx]);
        assert!(upf_rab_mut.mesh().rab()[rab_idx] > 0.0);

        let sp_orig = vec![MixedBasisSpecies {
            label: "X",
            potential: &upf_orig,
        }];
        let sp_rab_mut = vec![MixedBasisSpecies {
            label: "X",
            potential: &upf_rab_mut,
        }];
        let k = [0.17, -0.23, 0.11];
        let basis_pw = PlaneWaveBasis::at_k(&cell, Hartree(1.6), k).unwrap();
        let basis_aug = PlaneWaveBasis::at_k(&cell, Hartree(3.5), k).unwrap();
        let cfg = MixedBasisConfig::new(3.5);
        let space_orig =
            MixedBasisSpace::new(&cell, &basis_pw, &basis_aug, &atoms, &sp_orig, &cfg).unwrap();
        let space_mut =
            MixedBasisSpace::new(&cell, &basis_pw, &basis_aug, &atoms, &sp_rab_mut, &cfg).unwrap();

        // 1. Counterexample proof: mutating a single positive PP_RAB entry leaves PP_R and PP_PSWFC
        //    identical (so a legacy key without PP_RAB would have falsely allowed reuse), yet the
        //    actual phi_comp matrix changes materially because PP_RAB enters both normalization
        //    and the spherical-Bessel radial transform.
        let legacy_hash = |sp: &MixedBasisSpecies<'_>| -> u64 {
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            let mix = |h: &mut u64, v: u64| {
                *h ^= v;
                *h = h.wrapping_mul(0x0000_0100_0000_01b3);
            };
            for &r in sp.potential.mesh().r() {
                mix(&mut h, r.to_bits());
            }
            for wfc in sp.potential.atomic_wavefunctions().unwrap_or(&[]) {
                if wfc.l <= 3 {
                    mix(&mut h, wfc.l as u64);
                    for &v in &wfc.radial_times_r {
                        mix(&mut h, v.to_bits());
                    }
                }
            }
            h
        };
        assert_eq!(
            legacy_hash(&sp_orig[0]),
            legacy_hash(&sp_rab_mut[0]),
            "legacy PP_R+PP_PSWFC-only key falsely collided despite mutated PP_RAB"
        );
        let max_phi_diff = space_orig
            .phi_comp()
            .as_slice()
            .iter()
            .zip(space_mut.phi_comp().as_slice())
            .map(|(a, b)| (*a - *b).norm())
            .fold(0.0_f64, f64::max);
        assert!(
            max_phi_diff > 1e-4,
            "single PP_RAB mutation must materially change phi_comp (got {max_phi_diff:.3e})"
        );

        // 2. Fixed PhiCompStartKey MUST reject reuse for the mutated PP_RAB and match forced
        //    direct quadrature bit-for-bit (both serial and simulated 2-rank MPI).
        assert!(!space_orig.can_reuse_phi_comp_for_atomic_start(
            &cell,
            &atoms,
            &sp_rab_mut,
            space_orig.n_ao_raw(),
            false,
        ));
        let (guarded_ser, ok_g) = space_orig
            .build_atomic_start_basis(&cell, &basis_pw, &atoms, &sp_rab_mut, 6)
            .unwrap();
        let (direct_ser, ok_d) = space_orig
            .build_atomic_start_basis_distributed_inner(
                &SerialLocal,
                &cell,
                &basis_pw,
                &atoms,
                &sp_rab_mut,
                6,
                false,
                None,
            )
            .unwrap();
        assert_eq!(ok_g, ok_d);
        for (a, b) in guarded_ser.as_slice().iter().zip(direct_ser.as_slice()) {
            assert_eq!(a.re.to_bits(), b.re.to_bits());
            assert_eq!(a.im.to_bits(), b.im.to_bits());
        }

        // Also confirm the stale phi_comp reuse would have corrupted the start basis itself.
        let stale_proj = gemm(
            space_orig.chi(),
            MatrixOp::Adjoint,
            space_orig.phi_comp(),
            MatrixOp::Identity,
        )
        .unwrap();
        let fresh_proj = gemm(
            space_orig.chi(),
            MatrixOp::Adjoint,
            space_mut.phi_comp(),
            MatrixOp::Identity,
        )
        .unwrap();
        let max_proj_err = stale_proj
            .as_slice()
            .iter()
            .zip(fresh_proj.as_slice())
            .map(|(a, b)| (*a - *b).norm())
            .fold(0.0_f64, f64::max);
        assert!(
            max_proj_err > 1e-4,
            "stale phi_comp projection must differ materially from mutated PP_RAB (got {max_proj_err:.3e})"
        );
        eprintln!(
            "PR202-PP-RAB-COUNTEREXAMPLE rab_idx={rab_idx} rab_orig={:.6e} rab_mut={:.6e} legacy_hash_equal=true max_phi_diff={max_phi_diff:.6e} max_proj_err={max_proj_err:.6e} fixed_can_reuse=false direct_bit_diff=0",
            upf_orig.mesh().rab()[rab_idx],
            upf_rab_mut.mesh().rab()[rab_idx]
        );

        dft_mpi::simulate(2, |comm| {
            let sp_mpi = MixedBasisSpace::new_distributed(
                comm, &cell, &basis_pw, &basis_aug, &atoms, &sp_orig, &cfg,
            )
            .unwrap();
            assert!(!sp_mpi.can_reuse_phi_comp_for_atomic_start(
                &cell,
                &atoms,
                &sp_rab_mut,
                sp_mpi.n_ao_raw(),
                false,
            ));
            let (m_guarded, _) = sp_mpi
                .build_atomic_start_basis_distributed(
                    comm,
                    &cell,
                    &basis_pw,
                    &atoms,
                    &sp_rab_mut,
                    6,
                )
                .unwrap();
            let (m_direct, _) = sp_mpi
                .build_atomic_start_basis_distributed_inner(
                    comm,
                    &cell,
                    &basis_pw,
                    &atoms,
                    &sp_rab_mut,
                    6,
                    false,
                    None,
                )
                .unwrap();
            for (a, b) in m_guarded.as_slice().iter().zip(m_direct.as_slice()) {
                assert_eq!(a.re.to_bits(), b.re.to_bits());
                assert_eq!(a.im.to_bits(), b.im.to_bits());
            }

            // 3. Identical inputs (including PP_RAB) still reuse phi_comp bit-identically.
            assert!(sp_mpi.can_reuse_phi_comp_for_atomic_start(
                &cell,
                &atoms,
                &sp_orig,
                sp_mpi.n_ao_raw(),
                false,
            ));
            let (m_reused, _) = sp_mpi
                .build_atomic_start_basis_distributed(comm, &cell, &basis_pw, &atoms, &sp_orig, 6)
                .unwrap();
            let (m_orig_direct, _) = sp_mpi
                .build_atomic_start_basis_distributed_inner(
                    comm, &cell, &basis_pw, &atoms, &sp_orig, 6, false, None,
                )
                .unwrap();
            for (a, b) in m_reused.as_slice().iter().zip(m_orig_direct.as_slice()) {
                assert_eq!(a.re.to_bits(), b.re.to_bits());
                assert_eq!(a.im.to_bits(), b.im.to_bits());
            }
        });

        // Serial identical-input reuse still stays enabled and bit-identical.
        assert!(space_orig.can_reuse_phi_comp_for_atomic_start(
            &cell,
            &atoms,
            &sp_orig,
            space_orig.n_ao_raw(),
            false,
        ));
    }
}
