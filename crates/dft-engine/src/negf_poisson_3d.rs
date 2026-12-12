//! Stage 4D-3D: Scoped 3D self-consistent open-boundary Poisson–NEGF coupling
//! (`tight_binding_poisson_negf_3d_model`, pure I/O-free orchestration in
//! Hartree atomic units).
//!
//! Couples `dft_negf::keldysh_scf` (exact single-spin Keldysh nonequilibrium
//! density matrix and Landauer–Büttiker current for orthonormal two-terminal
//! Hamiltonians) to `dft_physics::mixed_poisson` (direct constant-permittivity
//! 3D mixed-boundary Poisson solver on an orthorhombic grid: periodic `(x, y)`,
//! Dirichlet electrode planes at `z_0 = 0` and `z_{nz - 1} = L_z`).
//!
//! # Scientific honesty scope
//! Every result carries the immutable model tag [`MODEL_TAG`] =
//! `"tight_binding_poisson_negf_3d_model"`:
//! - **Supported**: Orthonormal (`S = I`) localized-orbital two-terminal devices
//!   (`TwoTerminalSystem` or `WideBandSystem`) in **Hartree (`Ha`)** energy units,
//!   spin degeneracy `g_s in {1, 2}`, constant relative permittivity `eps_r >= 1`,
//!   periodic `(x, y)` / Dirichlet `z` orthorhombic Poisson grid, and explicit
//!   normalized interior-supported basis-to-grid maps (`SiteWeights` or
//!   `OrthonormalOrbitals`).
//! - **Rejected / unsupported**: Non-Hartree Hamiltonian units (e.g. `"eV"`),
//!   unnormalized or non-orthogonal full-matrix orbitals, orbitals with nonzero
//!   weight on Dirichlet boundary planes `k = 0` or `k = nz - 1`, non-orthorhombic
//!   cells, `eps_r < 1`, non-orthogonal overlap `S != I`, collinear/non-collinear
//!   spin polarization, spatially varying `eps(r)`, interior gate regions, and
//!   full 3D plane-wave Kohn–Sham DFT (`V_xc[n(r)]` + ionic cores).
//!
//! # Units, signs, and gauge contract
//! - Energy is in **Hartree (`Ha`)**, lengths in **Bohr**, charge in elementary
//!   charge `e = 1`, `4 * pi * eps_0 = 1`.
//! - Given bias `V` (`Ha`) and bias split `alpha_V`:
//!   `v_L = alpha_V * V`, `v_R = -(1 - alpha_V) * V`,
//!   `mu_L = E_F + v_L`, `mu_R = E_F + v_R`.
//! - `v_L, v_R` are **electron potential energy shifts** (`ElectronPotentialEnergyHa`):
//!   lead on-site blocks shift as `H_{L,00} + v_L I`, `H_{R,00} + v_R I`, and
//!   Dirichlet electrode electrostatic potentials are set via
//!   `DirichletZBoundary::uniform_electron_energies(v_L, v_R)` (`phi_L = -v_L`,
//!   `phi_R = -v_R` in `Ha / (+1e)`).
//! - Reference-subtracted electron density `delta_n_e(r)` (`Bohr^-3`) maps to
//!   aligned net electric charge density `rho(r) = rho_ext(r) - delta_n_e(r)`
//!   (`e / Bohr^3`).
//! - The 3D Poisson solution `phi(r)` (`Ha / (+1e)`) converts via
//!   `U_el(r) = -phi(r)` (`Ha`) and projects adjointly onto a strictly Hermitian
//!   device potential matrix `Delta H`:
//!   - `SiteWeights`: `Delta n_e(r) = sum_a dn_a w_a(r)`,
//!     `(Delta H)_{ab} = delta_{ab} sum_{g in int} w_a(r_g) U_el(r_g) dV`.
//!   - `OrthonormalOrbitals`: `Delta n_e(r) = g_s sum_{a,b} Re(d_rho_{ab}) psi_a(r) psi_b(r)`,
//!     `(Delta H)_{ab} = sum_{g in int} psi_a(r_g) U_el(r_g) psi_b(r_g) dV`.
//!
//! Both maps satisfy exact discrete charge conservation
//! `int delta_n_e dV = Tr(Delta rho_orb)`, exact variational adjointness
//! `Tr(Delta rho_orb Delta H) = int delta_n_e U_el dV`, and exact bias-gauge
//! covariance `U_el -> U_el + c  ==>  Delta H -> Delta H + c I`.

use dft_negf::greens::{
    self, GreensError, RetardedEnergy, adjoint, broadening, check_hermitian, hermiticity_deviation,
    resolvent, spectral,
};
use dft_negf::keldysh_scf::{
    ContourAnchor, DEFAULT_ANCHOR_TOL, DEFAULT_ANDERSON_DEPTH, DEFAULT_CONTOUR_TOL,
    DEFAULT_IMAG_AXIS_SCALE, DEFAULT_MAX_OZAKI_POLES, DEFAULT_MAX_QUAD_EVALS, DEFAULT_OZAKI_POLES,
    DEFAULT_QUAD_ABS_TOL, DEFAULT_QUAD_REL_TOL, DEFAULT_SCF_MAX_ITER, DEFAULT_SCF_MIXING,
    DEFAULT_SCF_TOL, DEFAULT_TAIL_MULTIPLIER, KeldyshConfig, KeldyshScfError, KeldyshSystem,
    MIN_TAIL_MULTIPLIER, WideBandSystem, keldysh_density_matrix,
};
use dft_negf::landauer_iv::{LandauerIvConfig, LandauerIvError, fermi_dirac, landauer_iv_point};
use dft_negf::two_terminal::{self, Lead, SolverSettings, TwoTerminalSystem};
use dft_physics::mixed_poisson::{
    ChargeDensityGrid, DirichletZBoundary, MixedPoissonDiagnostics, MixedPoissonError,
    MixedPoissonGrid, MixedPoissonSolver,
};
use dft_units::ElectronPotentialEnergyHa;
use faer::linalg::solvers::Solve;
use faer::{Mat, Side};
use ndarray::Array3;
use num_complex::Complex64 as C64;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::f64::consts::PI;
use thiserror::Error;

/// Immutable model provenance tag distinguishing this scoped orthonormal
/// tight-binding 3D Poisson–NEGF coupling from full 3D plane-wave KS-DFT.
pub const MODEL_TAG: &str = "tight_binding_poisson_negf_3d_model";

/// Default tolerance for interior discrete normalization `|sum w_a dV - 1|`.
pub const DEFAULT_BASIS_NORM_TOL: f64 = 1.0e-10;
/// Default tolerance for interior discrete orthonormality `||G - I||_inf`.
pub const DEFAULT_BASIS_ORTHO_TOL: f64 = 1.0e-10;
/// Maximum allowed weight/amplitude magnitude on clamped Dirichlet planes `k = 0, nz - 1`.
pub const DEFAULT_BOUNDARY_SUPPORT_TOL: f64 = 1.0e-14;
/// Minimum relative overlap eigenvalue accepted for symmetric Löwdin orthogonalization.
const LOWDIN_MIN_REL_EIG: f64 = 1.0e-10;

/// Fail-closed typed errors for 3D self-consistent Poisson–NEGF coupling.
#[derive(Debug, Error)]
pub enum NegfPoisson3dError {
    #[error(
        "unsupported Hamiltonian energy unit {unit:?}: 3D Poisson–NEGF coupling requires Hartree (\"Ha\" or \"hartree\")"
    )]
    UnsupportedEnergyUnit { unit: String },
    #[error("invalid parameter {what} = {value:e}")]
    InvalidParameter { what: &'static str, value: f64 },
    #[error("basis orbital count {basis_orbs} does not match device dimension {device_dim}")]
    BasisDimensionMismatch {
        basis_orbs: usize,
        device_dim: usize,
    },
    #[error("basis map grid shape {actual:?} does not match Poisson grid shape {expected:?}")]
    BasisGridMismatch {
        expected: [usize; 3],
        actual: [usize; 3],
    },
    #[error("basis orbital {orbital} has non-finite value")]
    NonFiniteBasis { orbital: usize },
    #[error("site weight orbital {orbital} has negative entry {min_value:e}")]
    NegativeSiteWeight { orbital: usize, min_value: f64 },
    #[error(
        "basis orbital {orbital} has nonzero support {max_abs:.3e} on Dirichlet boundary plane k=0 or k=nz-1 (limit {tolerance:.3e})"
    )]
    BoundarySupportViolation {
        orbital: usize,
        max_abs: f64,
        tolerance: f64,
    },
    #[error(
        "basis orbital {orbital} discrete interior norm {norm:.12e} deviates from 1.0 by {deviation:.3e} (limit {tolerance:.3e})"
    )]
    BasisNormalization {
        orbital: usize,
        norm: f64,
        deviation: f64,
        tolerance: f64,
    },
    #[error(
        "real-space orbitals are not discretely orthonormal on interior planes: max |G_ab - delta_ab| = {max_error:.3e} (limit {tolerance:.3e})"
    )]
    BasisNonOrthogonal { max_error: f64, tolerance: f64 },
    #[error(
        "raw basis overlap matrix is singular or ill-conditioned (min_eig={min_eigenvalue:.3e}, max_eig={max_eigenvalue:.3e})"
    )]
    SingularBasisOverlap {
        min_eigenvalue: f64,
        max_eigenvalue: f64,
    },
    #[error("external charge grid shape {actual:?} does not match Poisson grid shape {expected:?}")]
    ExternalChargeShapeMismatch {
        expected: [usize; 3],
        actual: Vec<usize>,
    },
    #[error("external charge density contains non-finite values")]
    NonFiniteExternalCharge,
    #[error(
        "explicit reference density matrix shape ({rows}x{cols}) does not match device dimension {expected}"
    )]
    ReferenceShapeMismatch {
        expected: usize,
        rows: usize,
        cols: usize,
    },
    #[error("reference density matrix is not Hermitian (deviation {deviation:.3e})")]
    NonHermitianReference { deviation: f64 },
    #[error("projected device potential matrix is not Hermitian (deviation {deviation:.3e})")]
    NonHermitianProjectedPotential { deviation: f64 },
    #[error(
        "3D Poisson–NEGF SCF did not converge in {iterations}/{max_iterations} iterations (last ||Delta H_out - Delta H_in||_inf = {last_residual:.3e} Ha > tol {tolerance:.3e} Ha)"
    )]
    ScfNotConverged {
        iterations: usize,
        max_iterations: usize,
        last_residual: f64,
        tolerance: f64,
    },
    #[error(
        "signed-terminal Meir–Wingreen bias-window quadrature did not converge in {evaluations} evaluations (err={error_estimate:.3e})"
    )]
    SignedTerminalQuadratureNotConverged {
        evaluations: usize,
        error_estimate: f64,
    },
    #[error(transparent)]
    Poisson(#[from] MixedPoissonError),
    #[error(transparent)]
    Keldysh(#[from] KeldyshScfError),
    #[error(transparent)]
    Landauer(#[from] LandauerIvError),
    #[error(transparent)]
    Greens(#[from] GreensError),
}

/// Which representation couples the device orbital basis to the 3D Poisson grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BasisProjectionKind {
    /// Nonnegative normalized site shape functions `w_a(r) >= 0` (`Bohr^-3`),
    /// mapping diagonal excess occupations `dn_a` to `delta_n_e(r)` and
    /// projecting `U_el(r)` to diagonal on-site energies `(Delta H)_{aa}`.
    SiteWeights,
    /// Discretely orthonormal real-space orbitals `psi_a(r)` (`Bohr^-3/2`) with
    /// interior Gram matrix `G = I`, mapping the full Hermitian excess density
    /// matrix `Delta rho_{ab}` to `delta_n_e(r)` and projecting `U_el(r)` to a
    /// full real-symmetric (Hermitian) matrix `(Delta H)_{ab}`.
    OrthonormalOrbitals,
}

#[derive(Debug, Clone)]
enum BasisMapData {
    SiteWeights {
        /// `weights[orb]` has shape `[nx, ny, nz]`, zero on `k = 0, nz - 1`,
        /// nonnegative, with `sum_{int} w * dV == 1`.
        weights: Vec<Array3<f64>>,
    },
    OrthonormalOrbitals {
        /// `orbitals[orb]` has shape `[nx, ny, nz]`, zero on `k = 0, nz - 1`,
        /// with interior Gram matrix `||G - I||_inf <= ortho_tol`.
        orbitals: Vec<Array3<f64>>,
    },
}

/// Validated, interior-supported mapping between the device orbital basis and
/// the 3D orthorhombic Poisson grid.
#[derive(Debug, Clone)]
pub struct BasisGridMap {
    grid: MixedPoissonGrid,
    num_orbitals: usize,
    data: BasisMapData,
    max_norm_error: f64,
    max_overlap_error: f64,
}

impl BasisGridMap {
    /// Construct a site-diagonal probability-weight map from nonnegative
    /// interior-supported shape functions `w_a(r)` (`Bohr^-3`) with
    /// `|sum_{int} w_a dV - 1| <= DEFAULT_BASIS_NORM_TOL`.
    pub fn from_site_weights(
        grid: MixedPoissonGrid,
        weights: Vec<Array3<f64>>,
    ) -> Result<Self, NegfPoisson3dError> {
        if weights.is_empty() {
            return Err(NegfPoisson3dError::InvalidParameter {
                what: "basis orbital count",
                value: 0.0,
            });
        }
        let dims = grid.dims();
        let dv = grid.voxel_volume_bohr3();
        let mut max_norm_error = 0.0_f64;

        for (orb, w) in weights.iter().enumerate() {
            validate_orbital_array(orb, dims, w)?;
            let mut min_val = 0.0_f64;
            for &v in w {
                if v < min_val {
                    min_val = v;
                }
            }
            if min_val < 0.0 {
                return Err(NegfPoisson3dError::NegativeSiteWeight {
                    orbital: orb,
                    min_value: min_val,
                });
            }
            let integral = interior_sum(w) * dv;
            let dev = (integral - 1.0).abs();
            if !dev.is_finite() || dev > DEFAULT_BASIS_NORM_TOL {
                return Err(NegfPoisson3dError::BasisNormalization {
                    orbital: orb,
                    norm: integral,
                    deviation: dev,
                    tolerance: DEFAULT_BASIS_NORM_TOL,
                });
            }
            max_norm_error = max_norm_error.max(dev);
        }

        Ok(Self {
            grid,
            num_orbitals: weights.len(),
            data: BasisMapData::SiteWeights { weights },
            max_norm_error,
            max_overlap_error: 0.0,
        })
    }

    /// Construct exact uniform planar weights placing orbital `a` on interior
    /// plane `k = a + 1` (`w_a(i, j, k) = delta_{k, a + 1} / (L_x L_y dz)`).
    ///
    /// Requires `grid.dims()[2] == num_sites + 2`. In this limit, the 3D
    /// mixed-boundary Poisson–NEGF equations reduce identically to the 1D
    /// discrete Dirichlet Poisson–NEGF model with
    /// `kappa_1d = 4 * pi * dz / (eps_r * L_x * L_y)`.
    pub fn uniform_planar_sites(
        grid: MixedPoissonGrid,
        num_sites: usize,
    ) -> Result<Self, NegfPoisson3dError> {
        if num_sites == 0 {
            return Err(NegfPoisson3dError::InvalidParameter {
                what: "num_sites",
                value: 0.0,
            });
        }
        let [nx, ny, nz] = grid.dims();
        if nz != num_sites + 2 {
            return Err(NegfPoisson3dError::InvalidParameter {
                what: "grid nz (expected num_sites + 2 for planar mapping)",
                value: nz as f64,
            });
        }
        let slab_vol = grid.transverse_area_bohr2() * grid.spacing_bohr()[2].0;
        let inv_slab_vol = 1.0 / slab_vol;
        let mut weights = Vec::with_capacity(num_sites);
        for site in 0..num_sites {
            let mut w = Array3::<f64>::zeros((nx, ny, nz));
            let k = site + 1;
            for i in 0..nx {
                for j in 0..ny {
                    w[[i, j, k]] = inv_slab_vol;
                }
            }
            weights.push(w);
        }
        Self::from_site_weights(grid, weights)
    }

    /// Construct normalized 3D periodic-`(x, y)` / interior-`z` Gaussian site
    /// weight clouds centered at `centers_bohr` with widths `sigmas_bohr`.
    ///
    /// Boundary planes `k = 0` and `k = nz - 1` are strictly zeroed before
    /// discrete interior normalization so no charge leaks onto Dirichlet planes.
    pub fn localized_gaussian_site_weights(
        grid: MixedPoissonGrid,
        centers_bohr: &[[f64; 3]],
        sigmas_bohr: &[f64],
    ) -> Result<Self, NegfPoisson3dError> {
        if centers_bohr.is_empty() || centers_bohr.len() != sigmas_bohr.len() {
            return Err(NegfPoisson3dError::InvalidParameter {
                what: "gaussian centers/sigmas length",
                value: centers_bohr.len() as f64,
            });
        }
        let dims = grid.dims();
        let dv = grid.voxel_volume_bohr3();
        let mut weights = Vec::with_capacity(centers_bohr.len());
        for (&center, &sigma) in centers_bohr.iter().zip(sigmas_bohr.iter()) {
            let mut g = sample_interior_gaussian(&grid, center, sigma)?;
            let norm = interior_sum(&g) * dv;
            if !norm.is_finite() || norm <= 1.0e-30 {
                return Err(NegfPoisson3dError::InvalidParameter {
                    what: "gaussian interior support integral",
                    value: norm,
                });
            }
            let inv_norm = 1.0 / norm;
            for i in 0..dims[0] {
                for j in 0..dims[1] {
                    for k in 1..(dims[2] - 1) {
                        g[[i, j, k]] *= inv_norm;
                    }
                }
            }
            weights.push(g);
        }
        Self::from_site_weights(grid, weights)
    }

    /// Construct a full-matrix projection map from already discretely
    /// orthonormal real-space orbitals `psi_a(r)` (`Bohr^-3/2`), strictly zero
    /// on `k = 0, nz - 1`, failing closed if `||G - I||_inf > DEFAULT_BASIS_ORTHO_TOL`.
    pub fn from_orthonormal_real_orbitals(
        grid: MixedPoissonGrid,
        orbitals: Vec<Array3<f64>>,
    ) -> Result<Self, NegfPoisson3dError> {
        if orbitals.is_empty() {
            return Err(NegfPoisson3dError::InvalidParameter {
                what: "basis orbital count",
                value: 0.0,
            });
        }
        let dims = grid.dims();
        for (orb, psi) in orbitals.iter().enumerate() {
            validate_orbital_array(orb, dims, psi)?;
        }
        let gram = compute_interior_gram(&grid, &orbitals);
        let (max_norm_error, max_overlap_error) = gram_errors(&gram);
        if !max_overlap_error.is_finite() || max_overlap_error > DEFAULT_BASIS_ORTHO_TOL {
            return Err(NegfPoisson3dError::BasisNonOrthogonal {
                max_error: max_overlap_error,
                tolerance: DEFAULT_BASIS_ORTHO_TOL,
            });
        }
        Ok(Self {
            grid,
            num_orbitals: orbitals.len(),
            data: BasisMapData::OrthonormalOrbitals { orbitals },
            max_norm_error,
            max_overlap_error,
        })
    }

    /// Build a discretely orthonormal real-space orbital map by applying
    /// symmetric Löwdin orthogonalization `psi_tilde = G^{-1/2} psi` on the
    /// interior planes `k = 1..nz - 1` of `grid`.
    ///
    /// Fails closed if any raw orbital has non-finite entries, violates
    /// boundary support, or if the overlap matrix `G` is singular /
    /// ill-conditioned.
    pub fn from_lowdin_orthogonalized_real_orbitals(
        grid: MixedPoissonGrid,
        raw_orbitals: &[Array3<f64>],
    ) -> Result<Self, NegfPoisson3dError> {
        if raw_orbitals.is_empty() {
            return Err(NegfPoisson3dError::InvalidParameter {
                what: "raw orbital count",
                value: 0.0,
            });
        }
        let dims = grid.dims();
        for (orb, psi) in raw_orbitals.iter().enumerate() {
            validate_orbital_array(orb, dims, psi)?;
        }
        let n = raw_orbitals.len();
        let gram = compute_interior_gram(&grid, raw_orbitals);
        let evd = gram.self_adjoint_eigen(Side::Lower).map_err(|_| {
            NegfPoisson3dError::SingularBasisOverlap {
                min_eigenvalue: f64::NAN,
                max_eigenvalue: f64::NAN,
            }
        })?;
        let s_vec = evd.S().column_vector();
        let u = evd.U();
        let mut min_eig = f64::INFINITY;
        let mut max_eig = f64::NEG_INFINITY;
        for k in 0..n {
            let lam = s_vec[k];
            min_eig = min_eig.min(lam);
            max_eig = max_eig.max(lam);
        }
        if !min_eig.is_finite()
            || !max_eig.is_finite()
            || max_eig <= 0.0
            || min_eig <= LOWDIN_MIN_REL_EIG * max_eig
        {
            return Err(NegfPoisson3dError::SingularBasisOverlap {
                min_eigenvalue: min_eig,
                max_eigenvalue: max_eig,
            });
        }

        // G^{-1/2} = U diag(lambda^{-1/2}) U^T.
        let mut inv_sqrt_g = Mat::<f64>::zeros(n, n);
        for a in 0..n {
            for b in 0..n {
                let mut sum = 0.0_f64;
                for k in 0..n {
                    sum += u[(a, k)] * s_vec[k].powf(-0.5) * u[(b, k)];
                }
                inv_sqrt_g[(a, b)] = sum;
            }
        }

        let [nx, ny, nz] = dims;
        let mut ortho = Vec::with_capacity(n);
        for a in 0..n {
            let mut psi_a = Array3::<f64>::zeros((nx, ny, nz));
            for (b, raw_b) in raw_orbitals.iter().enumerate() {
                let coeff = inv_sqrt_g[(a, b)];
                for i in 0..nx {
                    for j in 0..ny {
                        for k in 1..(nz - 1) {
                            psi_a[[i, j, k]] += coeff * raw_b[[i, j, k]];
                        }
                    }
                }
            }
            ortho.push(psi_a);
        }
        Self::from_orthonormal_real_orbitals(grid, ortho)
    }

    /// Convenience constructor building Löwdin-orthogonalized 3D Gaussian real
    /// orbitals centered at `centers_bohr` with widths `sigmas_bohr`.
    pub fn lowdin_gaussian_orbitals(
        grid: MixedPoissonGrid,
        centers_bohr: &[[f64; 3]],
        sigmas_bohr: &[f64],
    ) -> Result<Self, NegfPoisson3dError> {
        if centers_bohr.is_empty() || centers_bohr.len() != sigmas_bohr.len() {
            return Err(NegfPoisson3dError::InvalidParameter {
                what: "gaussian centers/sigmas length",
                value: centers_bohr.len() as f64,
            });
        }
        let mut raw = Vec::with_capacity(centers_bohr.len());
        for (&center, &sigma) in centers_bohr.iter().zip(sigmas_bohr.iter()) {
            raw.push(sample_interior_gaussian(&grid, center, sigma)?);
        }
        Self::from_lowdin_orthogonalized_real_orbitals(grid, &raw)
    }

    pub const fn grid(&self) -> MixedPoissonGrid {
        self.grid
    }

    pub const fn num_orbitals(&self) -> usize {
        self.num_orbitals
    }

    pub const fn kind(&self) -> BasisProjectionKind {
        match self.data {
            BasisMapData::SiteWeights { .. } => BasisProjectionKind::SiteWeights,
            BasisMapData::OrthonormalOrbitals { .. } => BasisProjectionKind::OrthonormalOrbitals,
        }
    }

    pub const fn max_norm_error(&self) -> f64 {
        self.max_norm_error
    }

    pub const fn max_overlap_error(&self) -> f64 {
        self.max_overlap_error
    }

    /// Map a reference-subtracted single-spin density matrix
    /// `delta_rho_single = rho - rho_ref` (scaled by `spin_degeneracy`) onto the
    /// 3D real-space excess electron number density `delta_n_e(x, y, z)` (`Bohr^-3`).
    pub fn map_excess_electron_density(
        &self,
        delta_rho_single: &Mat<C64>,
        spin_degeneracy: u8,
    ) -> Result<Array3<f64>, NegfPoisson3dError> {
        let n = self.num_orbitals;
        if delta_rho_single.nrows() != n || delta_rho_single.ncols() != n {
            return Err(NegfPoisson3dError::ReferenceShapeMismatch {
                expected: n,
                rows: delta_rho_single.nrows(),
                cols: delta_rho_single.ncols(),
            });
        }
        let gs = f64::from(spin_degeneracy);
        let [nx, ny, nz] = self.grid.dims();
        let mut delta_ne = Array3::<f64>::zeros((nx, ny, nz));

        match &self.data {
            BasisMapData::SiteWeights { weights } => {
                for (a, w_a) in weights.iter().enumerate() {
                    let dn_a = gs * delta_rho_single[(a, a)].re;
                    if dn_a == 0.0 {
                        continue;
                    }
                    for i in 0..nx {
                        for j in 0..ny {
                            for k in 1..(nz - 1) {
                                delta_ne[[i, j, k]] += dn_a * w_a[[i, j, k]];
                            }
                        }
                    }
                }
            }
            BasisMapData::OrthonormalOrbitals { orbitals } => {
                // Symmetrize Re(delta_rho) explicitly because real orbitals pair
                // `(a, b)` and `(b, a)` symmetrically: imaginary parts cancel identically.
                for a in 0..n {
                    let d_aa = gs * delta_rho_single[(a, a)].re;
                    let psi_a = &orbitals[a];
                    if d_aa != 0.0 {
                        for i in 0..nx {
                            for j in 0..ny {
                                for k in 1..(nz - 1) {
                                    let p = psi_a[[i, j, k]];
                                    delta_ne[[i, j, k]] += d_aa * p * p;
                                }
                            }
                        }
                    }
                    for b in (a + 1)..n {
                        let d_ab = gs * (delta_rho_single[(a, b)].re + delta_rho_single[(b, a)].re);
                        if d_ab == 0.0 {
                            continue;
                        }
                        let psi_b = &orbitals[b];
                        for i in 0..nx {
                            for j in 0..ny {
                                for k in 1..(nz - 1) {
                                    delta_ne[[i, j, k]] +=
                                        d_ab * psi_a[[i, j, k]] * psi_b[[i, j, k]];
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(delta_ne)
    }

    /// Project a real-space electron potential energy field `U_el(x, y, z)` (`Ha`)
    /// onto a strictly Hermitian device Hamiltonian shift matrix `Delta H` (`Ha`).
    pub fn project_electron_potential(
        &self,
        u_el_ha: &Array3<f64>,
    ) -> Result<Mat<C64>, NegfPoisson3dError> {
        let dims = self.grid.dims();
        if u_el_ha.shape() != dims {
            return Err(NegfPoisson3dError::BasisGridMismatch {
                expected: dims,
                actual: [u_el_ha.shape()[0], u_el_ha.shape()[1], u_el_ha.shape()[2]],
            });
        }
        if u_el_ha.iter().any(|v| !v.is_finite()) {
            return Err(NegfPoisson3dError::InvalidParameter {
                what: "electron_potential_energy_ha",
                value: f64::NAN,
            });
        }
        let [nx, ny, nz] = dims;
        let dv = self.grid.voxel_volume_bohr3();
        let n = self.num_orbitals;
        let mut delta_h = Mat::<C64>::zeros(n, n);

        match &self.data {
            BasisMapData::SiteWeights { weights } => {
                for (a, w_a) in weights.iter().enumerate() {
                    let mut sum = 0.0_f64;
                    for i in 0..nx {
                        for j in 0..ny {
                            for k in 1..(nz - 1) {
                                sum += w_a[[i, j, k]] * u_el_ha[[i, j, k]];
                            }
                        }
                    }
                    delta_h[(a, a)] = C64::new(sum * dv, 0.0);
                }
            }
            BasisMapData::OrthonormalOrbitals { orbitals } => {
                for a in 0..n {
                    let psi_a = &orbitals[a];
                    for b in a..n {
                        let psi_b = &orbitals[b];
                        let mut sum = 0.0_f64;
                        for i in 0..nx {
                            for j in 0..ny {
                                for k in 1..(nz - 1) {
                                    sum += psi_a[[i, j, k]] * u_el_ha[[i, j, k]] * psi_b[[i, j, k]];
                                }
                            }
                        }
                        let val = C64::new(sum * dv, 0.0);
                        delta_h[(a, b)] = val;
                        delta_h[(b, a)] = val;
                    }
                }
            }
        }
        Ok(delta_h)
    }

    fn packed_len(&self) -> usize {
        let n = self.num_orbitals;
        match self.data {
            BasisMapData::SiteWeights { .. } => n,
            BasisMapData::OrthonormalOrbitals { .. } => n * (n + 1) / 2,
        }
    }

    fn pack_delta_h(&self, dh: &Mat<C64>) -> Vec<f64> {
        let n = self.num_orbitals;
        let mut out = Vec::with_capacity(self.packed_len());
        match self.data {
            BasisMapData::SiteWeights { .. } => {
                for a in 0..n {
                    out.push(dh[(a, a)].re);
                }
            }
            BasisMapData::OrthonormalOrbitals { .. } => {
                for a in 0..n {
                    for b in a..n {
                        out.push(0.5 * (dh[(a, b)].re + dh[(b, a)].re));
                    }
                }
            }
        }
        out
    }

    fn unpack_delta_h(&self, packed: &[f64]) -> Mat<C64> {
        let n = self.num_orbitals;
        let mut dh = Mat::<C64>::zeros(n, n);
        match self.data {
            BasisMapData::SiteWeights { .. } => {
                for (a, &val) in packed.iter().enumerate() {
                    dh[(a, a)] = C64::new(val, 0.0);
                }
            }
            BasisMapData::OrthonormalOrbitals { .. } => {
                let mut idx = 0_usize;
                for a in 0..n {
                    for b in a..n {
                        let val = C64::new(packed[idx], 0.0);
                        dh[(a, b)] = val;
                        dh[(b, a)] = val;
                        idx += 1;
                    }
                }
            }
        }
        dh
    }
}

/// Reference density matrix convention for `delta_rho = rho - rho_ref`.
#[derive(Debug, Clone)]
pub enum ReferenceDensityMatrix {
    /// Compute the zero-bias equilibrium Keldysh density matrix `rho_eq(E_F, kT_L)`
    /// of the unshifted base Hamiltonian (with `v_L = v_R = 0`, `rho_ext = 0`).
    /// Guarantees exact zero-bias invariance when `V = 0`, `kT_L = kT_R`, and `rho_ext = 0`.
    EquilibriumZeroBias,
    /// Caller-supplied single-spin Hermitian reference density matrix `rho_ref`.
    ExplicitSingleSpin(Mat<C64>),
}

/// Configuration for 3D self-consistent open-boundary Poisson–NEGF.
#[derive(Debug, Clone)]
pub struct NegfPoisson3dConfig {
    /// Equilibrium Fermi level `E_F` in Hartree (`Ha`).
    pub fermi_energy_ha: f64,
    /// Applied bias `V = mu_L - mu_R` in Hartree (`Ha`, atomic units `e = 1`).
    pub bias_ha: f64,
    /// Bias-split gauge parameter `alpha_V`: `v_L = alpha_V * V`, `v_R = -(1 - alpha_V) * V`.
    pub bias_split: f64,
    /// Left lead thermal energy `k_B T_L` in Hartree (`Ha`, `>= 0`).
    pub kt_left_ha: f64,
    /// Right lead thermal energy `k_B T_R` in Hartree (`Ha`, `>= 0`).
    pub kt_right_ha: f64,
    /// Spin degeneracy `g_s in {1, 2}`.
    pub spin_degeneracy: u8,
    /// Constant relative permittivity `eps_r >= 1.0`.
    pub relative_permittivity: f64,
    /// Optional fixed external net charge density `rho_ext(x, y, z)` (`e / Bohr^3`),
    /// e.g. a transverse asymmetric impurity or lateral dipole. `None` = zero.
    pub external_charge_e_per_bohr3: Option<Array3<f64>>,
    /// Reference density subtraction mode.
    pub reference_density: ReferenceDensityMatrix,
    /// Outer SCF convergence tolerance on `||Delta H_out - Delta H_in||_inf` in `Ha`.
    pub tol_scf_ha: f64,
    /// Maximum outer SCF iterations.
    pub max_iterations: usize,
    /// Linear / Anderson mixing damping `beta in (0, 1]`.
    pub mixing: f64,
    /// Anderson history depth (`>= 2` enables Anderson/Pulay; `< 2` uses damped linear mixing).
    pub anderson_depth: usize,
    /// Initial Ozaki pole count.
    pub ozaki_poles: usize,
    /// Maximum Ozaki pole count before failing closed.
    pub max_ozaki_poles: usize,
    /// Ozaki scalar Fermi certification tolerance.
    pub contour_tol: f64,
    /// Real-axis bias-window thermal tail multiplier (`>= 10.0`).
    pub tail_multiplier: f64,
    /// Real-axis quadrature absolute tolerance.
    pub quad_abs_tol: f64,
    /// Real-axis quadrature relative tolerance.
    pub quad_rel_tol: f64,
    /// Maximum real-axis quadrature evaluations.
    pub max_quad_evals: usize,
    /// Fail-closed dual-anchor Keldysh tolerance `||rho^(R) - rho^(L)||_F`.
    pub anchor_tol: Option<f64>,
}

impl NegfPoisson3dConfig {
    /// Symmetric bias split (`alpha_V = 0.5`), vacuum (`eps_r = 1.0`),
    /// spin-degenerate (`g_s = 2`), equilibrium-subtracted defaults.
    pub fn symmetric(
        fermi_energy_ha: f64,
        bias_ha: f64,
        kt_ha: f64,
        relative_permittivity: f64,
    ) -> Self {
        Self {
            fermi_energy_ha,
            bias_ha,
            bias_split: 0.5,
            kt_left_ha: kt_ha,
            kt_right_ha: kt_ha,
            spin_degeneracy: 2,
            relative_permittivity,
            external_charge_e_per_bohr3: None,
            reference_density: ReferenceDensityMatrix::EquilibriumZeroBias,
            tol_scf_ha: DEFAULT_SCF_TOL,
            max_iterations: DEFAULT_SCF_MAX_ITER,
            mixing: DEFAULT_SCF_MIXING,
            anderson_depth: DEFAULT_ANDERSON_DEPTH,
            ozaki_poles: DEFAULT_OZAKI_POLES,
            max_ozaki_poles: DEFAULT_MAX_OZAKI_POLES,
            contour_tol: DEFAULT_CONTOUR_TOL,
            tail_multiplier: DEFAULT_TAIL_MULTIPLIER,
            quad_abs_tol: DEFAULT_QUAD_ABS_TOL,
            quad_rel_tol: DEFAULT_QUAD_REL_TOL,
            max_quad_evals: DEFAULT_MAX_QUAD_EVALS,
            anchor_tol: Some(DEFAULT_ANCHOR_TOL),
        }
    }

    pub fn validate(
        &self,
        device_dim: usize,
        grid_dims: [usize; 3],
        hermiticity_tol: f64,
    ) -> Result<(), NegfPoisson3dError> {
        for (what, value) in [
            ("fermi_energy_ha", self.fermi_energy_ha),
            ("bias_ha", self.bias_ha),
            ("bias_split", self.bias_split),
            ("kt_left_ha", self.kt_left_ha),
            ("kt_right_ha", self.kt_right_ha),
            ("relative_permittivity", self.relative_permittivity),
            ("tol_scf_ha", self.tol_scf_ha),
            ("mixing", self.mixing),
            ("contour_tol", self.contour_tol),
            ("tail_multiplier", self.tail_multiplier),
            ("quad_abs_tol", self.quad_abs_tol),
            ("quad_rel_tol", self.quad_rel_tol),
        ] {
            if !value.is_finite() {
                return Err(NegfPoisson3dError::InvalidParameter { what, value });
            }
        }
        if !(0.0..=1.0).contains(&self.bias_split) {
            return Err(NegfPoisson3dError::InvalidParameter {
                what: "bias_split",
                value: self.bias_split,
            });
        }
        if self.kt_left_ha < 0.0 {
            return Err(NegfPoisson3dError::InvalidParameter {
                what: "kt_left_ha",
                value: self.kt_left_ha,
            });
        }
        if self.kt_right_ha < 0.0 {
            return Err(NegfPoisson3dError::InvalidParameter {
                what: "kt_right_ha",
                value: self.kt_right_ha,
            });
        }
        if self.spin_degeneracy != 1 && self.spin_degeneracy != 2 {
            return Err(NegfPoisson3dError::InvalidParameter {
                what: "spin_degeneracy",
                value: f64::from(self.spin_degeneracy),
            });
        }
        if self.relative_permittivity < 1.0 {
            return Err(NegfPoisson3dError::InvalidParameter {
                what: "relative_permittivity",
                value: self.relative_permittivity,
            });
        }
        if self.tol_scf_ha <= 0.0 {
            return Err(NegfPoisson3dError::InvalidParameter {
                what: "tol_scf_ha",
                value: self.tol_scf_ha,
            });
        }
        if self.max_iterations == 0 {
            return Err(NegfPoisson3dError::InvalidParameter {
                what: "max_iterations",
                value: 0.0,
            });
        }
        if self.mixing <= 0.0 || self.mixing > 1.0 {
            return Err(NegfPoisson3dError::InvalidParameter {
                what: "mixing",
                value: self.mixing,
            });
        }
        if self.ozaki_poles == 0 || self.max_ozaki_poles < self.ozaki_poles {
            return Err(NegfPoisson3dError::InvalidParameter {
                what: "ozaki_poles / max_ozaki_poles",
                value: self.ozaki_poles as f64,
            });
        }
        if self.contour_tol <= 0.0 {
            return Err(NegfPoisson3dError::InvalidParameter {
                what: "contour_tol",
                value: self.contour_tol,
            });
        }
        if self.tail_multiplier < MIN_TAIL_MULTIPLIER {
            return Err(NegfPoisson3dError::InvalidParameter {
                what: "tail_multiplier",
                value: self.tail_multiplier,
            });
        }
        if self.quad_abs_tol <= 0.0 || self.quad_rel_tol <= 0.0 || self.max_quad_evals < 15 {
            return Err(NegfPoisson3dError::InvalidParameter {
                what: "quadrature tolerances / max_quad_evals",
                value: self.max_quad_evals as f64,
            });
        }
        if let Some(tol) = self.anchor_tol
            && (!tol.is_finite() || tol <= 0.0)
        {
            return Err(NegfPoisson3dError::InvalidParameter {
                what: "anchor_tol",
                value: tol,
            });
        }
        if let Some(ref ext) = self.external_charge_e_per_bohr3 {
            if ext.shape() != grid_dims {
                return Err(NegfPoisson3dError::ExternalChargeShapeMismatch {
                    expected: grid_dims,
                    actual: ext.shape().to_vec(),
                });
            }
            if ext.iter().any(|v| !v.is_finite()) {
                return Err(NegfPoisson3dError::NonFiniteExternalCharge);
            }
        }
        if let ReferenceDensityMatrix::ExplicitSingleSpin(ref r) = self.reference_density {
            if r.nrows() != device_dim || r.ncols() != device_dim {
                return Err(NegfPoisson3dError::ReferenceShapeMismatch {
                    expected: device_dim,
                    rows: r.nrows(),
                    cols: r.ncols(),
                });
            }
            let dev = hermiticity_deviation(r);
            if !dev.is_finite() || dev > hermiticity_tol {
                return Err(NegfPoisson3dError::NonHermitianReference { deviation: dev });
            }
        }
        Ok(())
    }
}

/// Converged result and full physics/conservation audit of 3D Poisson–NEGF SCF.
#[derive(Debug, Clone)]
pub struct NegfPoisson3dResult {
    /// Immutable model tag (`"tight_binding_poisson_negf_3d_model"`).
    pub model: &'static str,
    pub energy_unit: String,
    pub projection_kind: BasisProjectionKind,
    pub grid: MixedPoissonGrid,
    pub relative_permittivity: f64,
    pub bias_ha: f64,
    pub bias_split: f64,
    pub mu_left_ha: f64,
    pub mu_right_ha: f64,
    pub v_left_ha: ElectronPotentialEnergyHa,
    pub v_right_ha: ElectronPotentialEnergyHa,
    pub spin_degeneracy: u8,
    /// Converged 3D electrostatic potential `phi(x, y, z)` in `Ha / (+1e)`.
    pub electrostatic_potential_ha_per_e: Array3<f64>,
    /// Converged 3D electron potential energy `U_el(x, y, z) = -phi(x, y, z)` in `Ha`.
    pub electron_potential_energy_ha: Array3<f64>,
    /// Converged 3D excess electron number density `delta_n_e(x, y, z)` in `Bohr^-3`.
    pub excess_electron_density_per_bohr3: Array3<f64>,
    /// Converged total net electric charge density `rho(x, y, z) = rho_ext - delta_n_e` (`e / Bohr^3`).
    pub net_charge_density_e_per_bohr3: Array3<f64>,
    /// Converged Hermitian projected device potential matrix `Delta H^*` in `Ha`.
    pub projected_delta_h_ha: Mat<C64>,
    /// Converged single-spin Keldysh density matrix `rho^*`.
    pub rho: Mat<C64>,
    /// Reference single-spin density matrix `rho_ref`.
    pub reference_rho: Mat<C64>,
    /// Spin-summed site occupations `n_a^* = g_s * Re(rho^*_{aa})`.
    pub occupations: Vec<f64>,
    /// Spin-summed reference site occupations `n_ref_a = g_s * Re(rho_ref_{aa})`.
    pub reference_occupations: Vec<f64>,
    /// Spin-summed excess orbital occupations `dn_a = n_a^* - n_ref_a`.
    pub excess_occupations: Vec<f64>,
    /// Total excess electron number `Delta N_e = g_s * Tr(rho^* - rho_ref)`.
    pub total_excess_electrons: f64,
    /// Total interior external charge `Q_ext,int = sum_{int} rho_ext dV` in `e`.
    pub interior_external_charge_e: f64,
    /// Basis-to-grid charge deposition conservation error
    /// `|Q_int - (Q_ext,int - Delta N_e)|` in `e` (separate from the Poisson
    /// solver's discrete Gauss-law flux balance in `poisson_diagnostics`).
    pub charge_deposition_error_e: f64,
    /// Self-consistent forward Landauer current (`T_LR` with `f_L - f_R`) in `e / h * Ha`.
    pub current_e_over_h: f64,
    /// Self-consistent forward Landauer current (`T_LR` with `f_L - f_R`) in Hartree a.u.
    pub current_au: f64,
    /// Self-consistent reverse-transmission Landauer current (`T_RL` with the
    /// same `f_L - f_R`) in Hartree a.u.
    pub current_reverse_au: f64,
    /// Forward/reverse transmission reciprocity error `|I(T_LR) - I(T_RL)|` in
    /// Hartree a.u. Note: both integrals share `f_L - f_R`, so this tests
    /// `T_LR = T_RL` reciprocity only, NOT signed-terminal current conservation.
    pub transmission_reciprocity_error_au: f64,
    /// Independent Meir–Wingreen left-lead signed influx integrated over the
    /// bias window `[E_lo, E_hi]`: `(g_s / 2*pi) int Tr[Gamma_L (f_L A + i G^<)] dE`
    /// in Hartree a.u. (positive = flowing from left lead into device).
    pub signed_terminal_window_left_au: f64,
    /// Independent Meir–Wingreen right-lead signed influx integrated over the
    /// bias window `[E_lo, E_hi]`: `(g_s / 2*pi) int Tr[Gamma_R (f_R A + i G^<)] dE`
    /// in Hartree a.u. (negative when current flows left-to-right).
    pub signed_terminal_window_right_au: f64,
    /// Bias-window signed-terminal continuity residual `|I_L^{in,win} + I_R^{in,win}|`
    /// in Hartree a.u. Includes explicit `O(eta)` leakage into numerical broadening `eta`
    /// for `TwoTerminalSystem` (and vanishes as `eta -> 0`).
    pub signed_terminal_window_continuity_error_au: f64,
    /// Maximum internal bond-current divergence `max_{i in interior} |sum_j J_{i->j}|`
    /// in Hartree a.u., computed directly from the converged Hermitian `H_D^*` and
    /// Keldysh density matrix `rho^*` over device sites with zero direct lead coupling
    /// (`None` when every site couples directly to a lead). Vanishes as `O(eta)`.
    pub max_interior_bond_divergence_au: Option<f64>,
    /// Outer SCF iteration count (`0` when initial vacuum ramp is already an exact fixed point).
    pub iterations: usize,
    /// Final outer SCF fixed-point residual `||Delta H_out - Delta H_in||_inf` in `Ha`.
    pub scf_delta_h_residual_ha: f64,
    /// Last-iteration 3D grid potential change `||U_el^(k) - U_el^(k-1)||_inf` in `Ha`.
    pub last_grid_potential_step_ha: f64,
    /// Relative Hermiticity deviation `||Delta H^* - (Delta H^*)^H||_F / max(||Delta H^*||_F, 1)`.
    pub delta_h_hermiticity_error_ha: f64,
    /// Dual-anchor Keldysh discrepancy `||rho^(R) - rho^(L)||_F` at convergence.
    pub anchor_diff_frob: f64,
    /// Ozaki poles used in the final equilibrium contour evaluation.
    pub ozaki_poles_used: usize,
    /// Independent real-space 7-point PDE residual and discrete Gauss-law diagnostics.
    pub poisson_diagnostics: MixedPoissonDiagnostics,
}

/// Solve the coupled 3D mixed-boundary Poisson–NEGF equations self-consistently
/// for an orthonormal Hartree-unit `TwoTerminalSystem` or `WideBandSystem`.
pub fn solve_poisson_negf_3d(
    base_system: KeldyshSystem<'_>,
    basis_map: &BasisGridMap,
    config: &NegfPoisson3dConfig,
    solver_settings: &SolverSettings,
) -> Result<NegfPoisson3dResult, NegfPoisson3dError> {
    validate_energy_unit_hartree(base_system.energy_unit())?;
    let n = base_system.device_dim();
    if basis_map.num_orbitals() != n {
        return Err(NegfPoisson3dError::BasisDimensionMismatch {
            basis_orbs: basis_map.num_orbitals(),
            device_dim: n,
        });
    }
    let grid = basis_map.grid();
    config.validate(n, grid.dims(), solver_settings.hermiticity_tol)?;

    // Validate base Hamiltonian early before running any Poisson or Keldysh work.
    match base_system {
        KeldyshSystem::TwoTerminal(tt) => two_terminal::validate(tt, solver_settings)?,
        KeldyshSystem::WideBand(wb) => wb.validate(solver_settings.hermiticity_tol)?,
    }

    let v_left = ElectronPotentialEnergyHa(config.bias_split * config.bias_ha);
    let v_right = ElectronPotentialEnergyHa(-(1.0 - config.bias_split) * config.bias_ha);
    let mu_left = config.fermi_energy_ha + v_left.0;
    let mu_right = config.fermi_energy_ha + v_right.0;

    let boundary = DirichletZBoundary::uniform_electron_energies(v_left, v_right)?;
    let mut poisson = MixedPoissonSolver::new(grid, config.relative_permittivity)?;

    let make_keldysh_cfg = |ml: f64, mr: f64, audit: bool| -> KeldyshConfig {
        KeldyshConfig {
            mu_left: ml,
            mu_right: mr,
            kt_left: config.kt_left_ha,
            kt_right: config.kt_right_ha,
            anchor: ContourAnchor::RightLead,
            ozaki_poles: config.ozaki_poles,
            max_ozaki_poles: config.max_ozaki_poles,
            contour_tol: config.contour_tol,
            imag_axis_scale: DEFAULT_IMAG_AXIS_SCALE,
            tail_multiplier: config.tail_multiplier,
            quad_abs_tol: config.quad_abs_tol,
            quad_rel_tol: config.quad_rel_tol,
            max_quad_evals: config.max_quad_evals,
            audit_dual_anchor: audit,
            anchor_tol: if audit { config.anchor_tol } else { None },
        }
    };

    // 1. Reference single-spin density matrix rho_ref.
    let rho_ref = match &config.reference_density {
        ReferenceDensityMatrix::EquilibriumZeroBias => {
            let mut eq_cfg =
                make_keldysh_cfg(config.fermi_energy_ha, config.fermi_energy_ha, false);
            eq_cfg.kt_right = config.kt_left_ha;
            keldysh_density_matrix(base_system, &eq_cfg, solver_settings)?.rho
        }
        ReferenceDensityMatrix::ExplicitSingleSpin(r) => r.clone(),
    };

    // 2. Initial guess: 3D Poisson solution for delta_n_e = 0 (vacuum ramp + optional rho_ext).
    let zero_ne = Array3::<f64>::zeros(grid.dims());
    let init_rho = combine_charge_density(config.external_charge_e_per_bohr3.as_ref(), &zero_ne)?;
    let init_sol = poisson.solve(&init_rho, &boundary)?;
    let init_u_el = init_sol.electron_potential_energy_ha();
    let init_dh = basis_map.project_electron_potential(&init_u_el)?;
    let mut x_cur = basis_map.pack_delta_h(&init_dh);
    let mut u_prev = init_u_el;
    let mut last_grid_potential_step_ha = 0.0_f64;

    let iter_kcfg = make_keldysh_cfg(mu_left, mu_right, false);
    let mut history: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    let mut converged_iters: Option<usize> = None;
    let mut last_residual = f64::INFINITY;
    let mut x_star = x_cur.clone();

    // 3. Outer SCF loop mixing on compact Hermitian projected potential Delta H.
    for iter in 1..=config.max_iterations {
        let dh_in = basis_map.unpack_delta_h(&x_cur);
        let shifted = Shifted3dSystem::from_base(base_system, &dh_in, v_left.0, v_right.0);
        let dens = keldysh_density_matrix(shifted.as_keldysh(), &iter_kcfg, solver_settings)?;
        let delta_rho = &dens.rho - &rho_ref;
        let delta_ne = basis_map.map_excess_electron_density(&delta_rho, config.spin_degeneracy)?;
        let total_charge =
            combine_charge_density(config.external_charge_e_per_bohr3.as_ref(), &delta_ne)?;
        let psol = poisson.solve(&total_charge, &boundary)?;
        let u_out = psol.electron_potential_energy_ha();
        let dh_out = basis_map.project_electron_potential(&u_out)?;
        let x_out = basis_map.pack_delta_h(&dh_out);

        let r: Vec<f64> = x_out.iter().zip(&x_cur).map(|(&xo, &xi)| xo - xi).collect();
        let res_inf = r.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        last_residual = res_inf;
        last_grid_potential_step_ha = max_abs_array3_diff(&u_out, &u_prev);
        u_prev = u_out;

        if res_inf <= config.tol_scf_ha {
            x_star = x_cur;
            converged_iters = Some(if iter == 1 && res_inf == 0.0 { 0 } else { iter });
            break;
        }

        if config.anderson_depth >= 2 {
            history.push((x_cur.clone(), r));
            if history.len() > config.anderson_depth {
                history.remove(0);
            }
            x_cur = anderson_mix_step(&history, config.mixing);
        } else {
            x_cur = x_cur
                .iter()
                .zip(&r)
                .map(|(&xi, &ri)| xi + config.mixing * ri)
                .collect();
        }
    }

    let Some(iterations) = converged_iters else {
        return Err(NegfPoisson3dError::ScfNotConverged {
            iterations: config.max_iterations,
            max_iterations: config.max_iterations,
            last_residual,
            tolerance: config.tol_scf_ha,
        });
    };

    // 4. Final verified evaluation at converged Delta H^*:
    //    - dual-anchor Keldysh audit,
    //    - full 3D Poisson residual + discrete Gauss-law balance,
    //    - Hermiticity check, separate charge-deposition check, transmission reciprocity,
    //      independent signed-terminal Meir–Wingreen influxes, and interior bond divergence.
    let dh_star = basis_map.unpack_delta_h(&x_star);
    let dh_herm_err = hermiticity_deviation(&dh_star);
    if !dh_herm_err.is_finite() || dh_herm_err > solver_settings.hermiticity_tol {
        return Err(NegfPoisson3dError::NonHermitianProjectedPotential {
            deviation: dh_herm_err,
        });
    }
    let final_shifted = Shifted3dSystem::from_base(base_system, &dh_star, v_left.0, v_right.0);
    let final_kcfg = make_keldysh_cfg(mu_left, mu_right, true);
    let final_dens =
        keldysh_density_matrix(final_shifted.as_keldysh(), &final_kcfg, solver_settings)?;
    let final_delta_rho = &final_dens.rho - &rho_ref;
    let final_delta_ne =
        basis_map.map_excess_electron_density(&final_delta_rho, config.spin_degeneracy)?;
    let final_charge =
        combine_charge_density(config.external_charge_e_per_bohr3.as_ref(), &final_delta_ne)?;
    let final_psol = poisson.solve(&final_charge, &boundary)?;
    let final_u_el = final_psol.electron_potential_energy_ha();
    let final_dh_check = basis_map.project_electron_potential(&final_u_el)?;

    let scf_delta_h_residual_ha = max_abs_mat_diff(&final_dh_check, &dh_star);

    let occupations = site_occupations(&final_dens.rho, config.spin_degeneracy);
    let reference_occupations = site_occupations(&rho_ref, config.spin_degeneracy);
    let excess_occupations: Vec<f64> = occupations
        .iter()
        .zip(&reference_occupations)
        .map(|(&ni, &nr)| ni - nr)
        .collect();
    let total_excess_electrons: f64 = excess_occupations.iter().sum();

    let dv = grid.voxel_volume_bohr3();
    let interior_external_charge_e = config
        .external_charge_e_per_bohr3
        .as_ref()
        .map_or(0.0, |ext| interior_sum(ext) * dv);
    let pdiag = final_psol.diagnostics();
    let expected_interior_charge_e = interior_external_charge_e - total_excess_electrons;
    let charge_deposition_error_e = (pdiag.interior_charge_e - expected_interior_charge_e).abs();

    // Forward (T_LR) and reverse (T_RL) Landauer–Büttiker transmission reciprocity audit.
    let mut iv_cfg = LandauerIvConfig::symmetric(config.fermi_energy_ha, config.kt_left_ha);
    iv_cfg.kt_left = config.kt_left_ha;
    iv_cfg.kt_right = config.kt_right_ha;
    iv_cfg.bias_split = config.bias_split;
    iv_cfg.spin_degeneracy = config.spin_degeneracy;
    iv_cfg.tail_multiplier = config.tail_multiplier;
    iv_cfg.abs_tol = config.quad_abs_tol;
    iv_cfg.rel_tol = config.quad_rel_tol;
    iv_cfg.max_evaluations = config.max_quad_evals;

    let iv_fwd = landauer_iv_point(
        |e| transmission_pair(final_shifted.as_keldysh(), e, solver_settings).map(|(t, _)| t),
        config.bias_ha,
        &iv_cfg,
    )?;
    let iv_rev = landauer_iv_point(
        |e| transmission_pair(final_shifted.as_keldysh(), e, solver_settings).map(|(_, tr)| tr),
        config.bias_ha,
        &iv_cfg,
    )?;
    let transmission_reciprocity_error_au = (iv_fwd.current_au - iv_rev.current_au).abs();

    // Independent signed-terminal Meir–Wingreen bias-window influxes (no T_LR = T_RL assumption).
    let (signed_terminal_window_left_au, signed_terminal_window_right_au) =
        integrate_signed_terminal_window(
            final_shifted.as_keldysh(),
            mu_left,
            config.kt_left_ha,
            mu_right,
            config.kt_right_ha,
            config.spin_degeneracy,
            config.tail_multiplier,
            config.quad_abs_tol,
            config.quad_rel_tol,
            config.max_quad_evals,
            None,
            solver_settings,
        )?;
    let signed_terminal_window_continuity_error_au =
        (signed_terminal_window_left_au + signed_terminal_window_right_au).abs();

    // Independent internal bond-current divergence from converged (H_D^*, rho^*).
    let final_h_device = match &final_shifted {
        Shifted3dSystem::TwoTerminal(tt) => &tt.device,
        Shifted3dSystem::WideBand(wb) => &wb.device,
    };
    let max_interior_bond_divergence_au = max_interior_bond_divergence_au(
        final_shifted.as_keldysh(),
        final_h_device,
        &final_dens.rho,
        config.spin_degeneracy,
    );

    Ok(NegfPoisson3dResult {
        model: MODEL_TAG,
        energy_unit: base_system.energy_unit().to_string(),
        projection_kind: basis_map.kind(),
        grid,
        relative_permittivity: config.relative_permittivity,
        bias_ha: config.bias_ha,
        bias_split: config.bias_split,
        mu_left_ha: mu_left,
        mu_right_ha: mu_right,
        v_left_ha: v_left,
        v_right_ha: v_right,
        spin_degeneracy: config.spin_degeneracy,
        electrostatic_potential_ha_per_e: final_psol.electrostatic_potential_ha_per_e().clone(),
        electron_potential_energy_ha: final_u_el,
        excess_electron_density_per_bohr3: final_delta_ne,
        net_charge_density_e_per_bohr3: final_charge.as_array().clone(),
        projected_delta_h_ha: dh_star,
        rho: final_dens.rho,
        reference_rho: rho_ref,
        occupations,
        reference_occupations,
        excess_occupations,
        total_excess_electrons,
        interior_external_charge_e,
        charge_deposition_error_e,
        current_e_over_h: iv_fwd.current_e_over_h,
        current_au: iv_fwd.current_au,
        current_reverse_au: iv_rev.current_au,
        transmission_reciprocity_error_au,
        signed_terminal_window_left_au,
        signed_terminal_window_right_au,
        signed_terminal_window_continuity_error_au,
        max_interior_bond_divergence_au,
        iterations,
        scf_delta_h_residual_ha,
        last_grid_potential_step_ha,
        delta_h_hermiticity_error_ha: dh_herm_err,
        anchor_diff_frob: final_dens.anchor_diff_frob.unwrap_or(0.0),
        ozaki_poles_used: final_dens.ozaki_poles_used,
        poisson_diagnostics: pdiag,
    })
}

enum Shifted3dSystem {
    TwoTerminal(Box<TwoTerminalSystem>),
    WideBand(WideBandSystem),
}

impl Shifted3dSystem {
    fn from_base(base: KeldyshSystem<'_>, delta_h: &Mat<C64>, v_left: f64, v_right: f64) -> Self {
        match base {
            KeldyshSystem::TwoTerminal(tt) => Self::TwoTerminal(Box::new(TwoTerminalSystem {
                device: &tt.device + delta_h,
                left: Lead {
                    h00: shift_diagonal_real(&tt.left.h00, v_left),
                    h01: tt.left.h01.clone(),
                },
                v_left_device: tt.v_left_device.clone(),
                right: Lead {
                    h00: shift_diagonal_real(&tt.right.h00, v_right),
                    h01: tt.right.h01.clone(),
                },
                v_device_right: tt.v_device_right.clone(),
                energy_unit: tt.energy_unit.clone(),
            })),
            KeldyshSystem::WideBand(wb) => Self::WideBand(WideBandSystem {
                device: &wb.device + delta_h,
                gamma_left: wb.gamma_left.clone(),
                gamma_right: wb.gamma_right.clone(),
                energy_unit: wb.energy_unit.clone(),
            }),
        }
    }

    fn as_keldysh(&self) -> KeldyshSystem<'_> {
        match self {
            Self::TwoTerminal(tt) => KeldyshSystem::TwoTerminal(tt),
            Self::WideBand(wb) => KeldyshSystem::WideBand(wb),
        }
    }
}

fn validate_energy_unit_hartree(unit: &str) -> Result<(), NegfPoisson3dError> {
    match unit.trim().to_ascii_lowercase().as_str() {
        "ha" | "hartree" => Ok(()),
        _ => Err(NegfPoisson3dError::UnsupportedEnergyUnit {
            unit: unit.to_string(),
        }),
    }
}

fn shift_diagonal_real(m: &Mat<C64>, shift: f64) -> Mat<C64> {
    let mut out = m.clone();
    let n = out.nrows().min(out.ncols());
    for i in 0..n {
        out[(i, i)] += C64::new(shift, 0.0);
    }
    out
}

fn site_occupations(rho: &Mat<C64>, spin_degeneracy: u8) -> Vec<f64> {
    let gs = f64::from(spin_degeneracy);
    (0..rho.nrows()).map(|i| gs * rho[(i, i)].re).collect()
}

fn combine_charge_density(
    external_charge: Option<&Array3<f64>>,
    delta_ne: &Array3<f64>,
) -> Result<ChargeDensityGrid, NegfPoisson3dError> {
    let net = match external_charge {
        Some(ext) => Array3::from_shape_fn(delta_ne.raw_dim(), |idx| ext[idx] - delta_ne[idx]),
        None => delta_ne.mapv(|v| -v),
    };
    Ok(ChargeDensityGrid::from_net_charge_e_per_bohr3(net)?)
}

fn validate_orbital_array(
    orbital: usize,
    expected_dims: [usize; 3],
    arr: &Array3<f64>,
) -> Result<(), NegfPoisson3dError> {
    if arr.shape() != expected_dims {
        return Err(NegfPoisson3dError::BasisGridMismatch {
            expected: expected_dims,
            actual: [arr.shape()[0], arr.shape()[1], arr.shape()[2]],
        });
    }
    if arr.iter().any(|v| !v.is_finite()) {
        return Err(NegfPoisson3dError::NonFiniteBasis { orbital });
    }
    let [nx, ny, nz] = expected_dims;
    let mut max_bc = 0.0_f64;
    for i in 0..nx {
        for j in 0..ny {
            max_bc = max_bc
                .max(arr[[i, j, 0]].abs())
                .max(arr[[i, j, nz - 1]].abs());
        }
    }
    if max_bc > DEFAULT_BOUNDARY_SUPPORT_TOL {
        return Err(NegfPoisson3dError::BoundarySupportViolation {
            orbital,
            max_abs: max_bc,
            tolerance: DEFAULT_BOUNDARY_SUPPORT_TOL,
        });
    }
    Ok(())
}

fn interior_sum(arr: &Array3<f64>) -> f64 {
    let shape = arr.shape();
    let (nx, ny, nz) = (shape[0], shape[1], shape[2]);
    let mut sum = 0.0_f64;
    for i in 0..nx {
        for j in 0..ny {
            for k in 1..(nz - 1) {
                sum += arr[[i, j, k]];
            }
        }
    }
    sum
}

fn compute_interior_gram(grid: &MixedPoissonGrid, orbitals: &[Array3<f64>]) -> Mat<f64> {
    let [nx, ny, nz] = grid.dims();
    let dv = grid.voxel_volume_bohr3();
    let n = orbitals.len();
    let mut gram = Mat::<f64>::zeros(n, n);
    for a in 0..n {
        for b in a..n {
            let mut sum = 0.0_f64;
            for i in 0..nx {
                for j in 0..ny {
                    for k in 1..(nz - 1) {
                        sum += orbitals[a][[i, j, k]] * orbitals[b][[i, j, k]];
                    }
                }
            }
            let val = sum * dv;
            gram[(a, b)] = val;
            gram[(b, a)] = val;
        }
    }
    gram
}

fn gram_errors(gram: &Mat<f64>) -> (f64, f64) {
    let n = gram.nrows();
    let mut max_norm = 0.0_f64;
    let mut max_all = 0.0_f64;
    for a in 0..n {
        for b in 0..n {
            let target = if a == b { 1.0 } else { 0.0 };
            let err = (gram[(a, b)] - target).abs();
            if a == b {
                max_norm = max_norm.max(err);
            }
            max_all = max_all.max(err);
        }
    }
    (max_norm, max_all)
}

fn sample_interior_gaussian(
    grid: &MixedPoissonGrid,
    center_bohr: [f64; 3],
    sigma_bohr: f64,
) -> Result<Array3<f64>, NegfPoisson3dError> {
    if center_bohr.iter().any(|v| !v.is_finite()) {
        return Err(NegfPoisson3dError::InvalidParameter {
            what: "gaussian center_bohr",
            value: f64::NAN,
        });
    }
    if !sigma_bohr.is_finite() || sigma_bohr <= 0.0 {
        return Err(NegfPoisson3dError::InvalidParameter {
            what: "gaussian sigma_bohr",
            value: sigma_bohr,
        });
    }
    let [nx, ny, nz] = grid.dims();
    let [lx, ly] = grid.periodic_transverse_lengths_bohr().map(|b| b.0);
    let inv_two_sig2 = 0.5 / (sigma_bohr * sigma_bohr);
    let mut out = Array3::<f64>::zeros((nx, ny, nz));
    for i in 0..nx {
        let x = grid.x_bohr(i).unwrap().0;
        let dx = min_periodic_delta(x - center_bohr[0], lx);
        for j in 0..ny {
            let y = grid.y_bohr(j).unwrap().0;
            let dy = min_periodic_delta(y - center_bohr[1], ly);
            for k in 1..(nz - 1) {
                let z = grid.z_bohr(k).unwrap().0;
                let dz = z - center_bohr[2];
                let r2 = dx * dx + dy * dy + dz * dz;
                out[[i, j, k]] = (-r2 * inv_two_sig2).exp();
            }
        }
    }
    Ok(out)
}

fn min_periodic_delta(delta: f64, period: f64) -> f64 {
    let mut d = delta.rem_euclid(period);
    if d > 0.5 * period {
        d -= period;
    }
    d
}

fn max_abs_mat_diff(a: &Mat<C64>, b: &Mat<C64>) -> f64 {
    let mut m = 0.0_f64;
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            m = m.max((a[(i, j)] - b[(i, j)]).norm());
        }
    }
    m
}

fn max_abs_array3_diff(a: &Array3<f64>, b: &Array3<f64>) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

fn transmission_pair(
    sys: KeldyshSystem<'_>,
    energy: f64,
    solver_settings: &SolverSettings,
) -> Result<(f64, f64), GreensError> {
    match sys {
        KeldyshSystem::TwoTerminal(tt) => {
            let pt = two_terminal::transmission_at(tt, energy, solver_settings)?;
            Ok((pt.transmission, pt.transmission_reverse))
        }
        KeldyshSystem::WideBand(wb) => {
            RetardedEnergy::new(energy, solver_settings.eta)?;
            let n = wb.device.nrows();
            let neg_half_i = C64::new(0.0, -0.5);
            let sigma = Mat::from_fn(n, n, |i, j| {
                neg_half_i * (wb.gamma_left[(i, j)] + wb.gamma_right[(i, j)])
            });
            let g = match resolvent(
                C64::new(energy, 0.0),
                &wb.device,
                &sigma,
                solver_settings.decimation.solve_residual_tol,
            ) {
                Ok(g) => g,
                Err(_) => resolvent(
                    C64::new(energy, solver_settings.eta),
                    &wb.device,
                    &sigma,
                    solver_settings.decimation.solve_residual_tol,
                )?,
            };
            let ga = adjoint(&g);
            let t_lr = greens::trace(&(&wb.gamma_left * &g * &wb.gamma_right * &ga)).re;
            let t_rl = greens::trace(&(&wb.gamma_right * &g * &wb.gamma_left * &ga)).re;
            Ok((t_lr, t_rl))
        }
    }
}

/// Regularized Anderson / Pulay acceleration with damped linear fallback.
fn anderson_mix_step(history: &[(Vec<f64>, Vec<f64>)], beta: f64) -> Vec<f64> {
    let m = history.len();
    let (v_last, r_last) = &history[m - 1];
    let n = v_last.len();
    let linear_fallback = || -> Vec<f64> { (0..n).map(|i| v_last[i] + beta * r_last[i]).collect() };
    if m < 2 {
        return linear_fallback();
    }
    let k = m - 1;
    let mut dv = vec![vec![0.0_f64; n]; k];
    let mut dr = vec![vec![0.0_f64; n]; k];
    for a in 0..k {
        let (va, ra) = &history[a];
        for i in 0..n {
            dv[a][i] = va[i] - v_last[i];
            dr[a][i] = ra[i] - r_last[i];
        }
    }
    let mut mat_a = Mat::<f64>::zeros(k, k);
    let mut rhs = Mat::<f64>::zeros(k, 1);
    let mut diag_max = 0.0_f64;
    for a in 0..k {
        for b in 0..k {
            let dot: f64 = (0..n).map(|i| dr[a][i] * dr[b][i]).sum();
            mat_a[(a, b)] = dot;
            if a == b {
                diag_max = diag_max.max(dot.abs());
            }
        }
        let dot_r: f64 = (0..n).map(|i| dr[a][i] * r_last[i]).sum();
        rhs[(a, 0)] = -dot_r;
    }
    if !diag_max.is_finite() || diag_max <= 1.0e-30 {
        return linear_fallback();
    }
    let reg = 1.0e-13 * diag_max;
    for a in 0..k {
        mat_a[(a, a)] += reg;
    }
    let lu = mat_a.partial_piv_lu();
    let c_vec = lu.solve(&rhs);
    let mut c_l1 = 0.0_f64;
    for a in 0..k {
        let ca = c_vec[(a, 0)];
        if !ca.is_finite() {
            return linear_fallback();
        }
        c_l1 += ca.abs();
    }
    if c_l1 > 1.0e4 {
        return linear_fallback();
    }
    let mut v_next = vec![0.0_f64; n];
    for i in 0..n {
        let mut v_opt = v_last[i];
        let mut r_opt = r_last[i];
        for a in 0..k {
            let ca = c_vec[(a, 0)];
            v_opt += ca * dv[a][i];
            r_opt += ca * dr[a][i];
        }
        let val = v_opt + beta * r_opt;
        if !val.is_finite() {
            return linear_fallback();
        }
        v_next[i] = val;
    }
    v_next
}

/// Pointwise Meir–Wingreen signed terminal influx integrands and Caroli
/// transmissions evaluated at energy `E`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SignedTerminalPoint {
    /// `Tr[Gamma_L (f_L A + i G^<)]` (positive = influx from left lead).
    pub j_left: f64,
    /// `Tr[Gamma_R (f_R A + i G^<)]` (negative when net current flows L -> R).
    pub j_right: f64,
    /// `Tr[Gamma_L G^R Gamma_R G^A]`.
    pub t_lr: f64,
    /// `Tr[Gamma_R G^R Gamma_L G^A]`.
    pub t_rl: f64,
}

/// Evaluate independent Meir–Wingreen signed terminal influx integrands
/// `j_alpha(E) = Tr[Gamma_alpha (f_alpha A + i G^<)]` directly from the computed
/// spectral function `A = i(G^R - G^A)` and `i G^< = -G^R (f_L Gamma_L + f_R Gamma_R) G^A`,
/// without assuming `A = G^R (Gamma_L + Gamma_R) G^A`.
///
/// Optional `extra_absorbing_gamma` adds a third absorbing reservoir self-energy
/// `-(i/2) Gamma_3` to the retarded resolvent (without adding it to `Sigma^<`)
/// for independent negative-control testing of terminal current leakage.
#[allow(clippy::too_many_arguments)]
pub fn meir_wingreen_signed_influx_at_energy(
    sys: KeldyshSystem<'_>,
    energy: f64,
    mu_left: f64,
    kt_left: f64,
    mu_right: f64,
    kt_right: f64,
    extra_absorbing_gamma: Option<&Mat<C64>>,
    solver_settings: &SolverSettings,
) -> Result<SignedTerminalPoint, GreensError> {
    RetardedEnergy::new(energy, solver_settings.eta)?;
    let n = match sys {
        KeldyshSystem::WideBand(wb) => wb.device.nrows(),
        KeldyshSystem::TwoTerminal(tt) => tt.device.nrows(),
    };
    if let Some(g3) = extra_absorbing_gamma {
        greens::check_shape("extra_absorbing_gamma", g3, n, n)?;
    }
    let (g, gamma_l, gamma_r) =
        real_axis_blocks_with_extra(sys, energy, extra_absorbing_gamma, solver_settings)?;
    let ga = adjoint(&g);
    let a_spec = spectral(&g);

    let fl = fermi_dirac(energy, mu_left, kt_left);
    let fr = fermi_dirac(energy, mu_right, kt_right);
    let n = gamma_l.nrows();
    let sigma_less_over_i = Mat::from_fn(n, n, |i, j| {
        C64::new(fl, 0.0) * gamma_l[(i, j)] + C64::new(fr, 0.0) * gamma_r[(i, j)]
    });
    // G^< = i G^R (f_L Gamma_L + f_R Gamma_R) G^A  ==>  i G^< = -G^R (f_L Gamma_L + f_R Gamma_R) G^A.
    let neg_i_g_less = &g * &sigma_less_over_i * &ga;
    let diff_l = Mat::from_fn(n, n, |i, j| {
        C64::new(fl, 0.0) * a_spec[(i, j)] - neg_i_g_less[(i, j)]
    });
    let diff_r = Mat::from_fn(n, n, |i, j| {
        C64::new(fr, 0.0) * a_spec[(i, j)] - neg_i_g_less[(i, j)]
    });

    let j_left = greens::trace(&(&gamma_l * &diff_l)).re;
    let j_right = greens::trace(&(&gamma_r * &diff_r)).re;
    let t_lr = greens::trace(&(&gamma_l * &g * &gamma_r * &ga)).re;
    let t_rl = greens::trace(&(&gamma_r * &g * &gamma_l * &ga)).re;
    Ok(SignedTerminalPoint {
        j_left,
        j_right,
        t_lr,
        t_rl,
    })
}

/// Integrate the independent Meir–Wingreen signed terminal influxes `(I_L^{in,win}, I_R^{in,win})`
/// in Hartree atomic units over the bias window `[min(mu_L, mu_R) - W*kT, max(mu_L, mu_R) + W*kT]`
/// using adaptive 15-point Gauss–Kronrod quadrature.
#[allow(clippy::too_many_arguments)]
pub fn integrate_signed_terminal_window(
    sys: KeldyshSystem<'_>,
    mu_left: f64,
    kt_left: f64,
    mu_right: f64,
    kt_right: f64,
    spin_degeneracy: u8,
    tail_multiplier: f64,
    abs_tol: f64,
    rel_tol: f64,
    max_evals: usize,
    extra_absorbing_gamma: Option<&Mat<C64>>,
    solver_settings: &SolverSettings,
) -> Result<(f64, f64), NegfPoisson3dError> {
    if !mu_left.is_finite()
        || !mu_right.is_finite()
        || !kt_left.is_finite()
        || kt_left < 0.0
        || !kt_right.is_finite()
        || kt_right < 0.0
        || !tail_multiplier.is_finite()
        || tail_multiplier < MIN_TAIL_MULTIPLIER
        || !abs_tol.is_finite()
        || abs_tol <= 0.0
        || !rel_tol.is_finite()
        || rel_tol <= 0.0
        || max_evals < 15
        || (spin_degeneracy != 1 && spin_degeneracy != 2)
    {
        return Err(NegfPoisson3dError::InvalidParameter {
            what: "signed-terminal window integration parameters",
            value: tail_multiplier,
        });
    }
    let kt_max = kt_left.max(kt_right);
    let e_lo = mu_left.min(mu_right) - tail_multiplier * kt_max;
    let e_hi = mu_left.max(mu_right) + tail_multiplier * kt_max;
    if (e_hi - e_lo).abs() <= 1.0e-15 {
        return Ok((0.0, 0.0));
    }

    let mut pts = vec![e_lo, e_hi];
    for p in [mu_left, mu_right] {
        if p > e_lo && p < e_hi {
            pts.push(p);
        }
    }
    if kt_max > 0.0 {
        for p in [
            mu_left.min(mu_right) - 10.0 * kt_max,
            mu_left.max(mu_right) + 10.0 * kt_max,
        ] {
            if p > e_lo && p < e_hi {
                pts.push(p);
            }
        }
    }
    pts.sort_by(f64::total_cmp);
    let min_sep = 1.0e-13 * (e_hi - e_lo).max(1.0);
    let mut knots: Vec<f64> = Vec::with_capacity(pts.len());
    for p in pts {
        if let Some(&last) = knots.last()
            && (p - last).abs() <= min_sep
        {
            continue;
        }
        knots.push(p);
    }

    let mut eval_fn = |e: f64| -> Result<(f64, f64), GreensError> {
        let pt = meir_wingreen_signed_influx_at_energy(
            sys,
            e,
            mu_left,
            kt_left,
            mu_right,
            kt_right,
            extra_absorbing_gamma,
            solver_settings,
        )?;
        Ok((pt.j_left, pt.j_right))
    };

    let mut heap: BinaryHeap<PairPanel> = BinaryHeap::new();
    let mut sum_l = 0.0_f64;
    let mut sum_r = 0.0_f64;
    let mut total_err = 0.0_f64;
    let mut evals = 0_usize;

    for w in knots.windows(2) {
        if evals + 15 > max_evals {
            return Err(NegfPoisson3dError::SignedTerminalQuadratureNotConverged {
                evaluations: evals,
                error_estimate: f64::INFINITY,
            });
        }
        let panel = eval_gk15_pair(w[0], w[1], &mut eval_fn, &mut evals)?;
        sum_l += panel.val_l;
        sum_r += panel.val_r;
        total_err += panel.err;
        heap.push(panel);
    }

    let prefactor = f64::from(spin_degeneracy) / (2.0 * PI);
    loop {
        let scale = sum_l.abs().max(sum_r.abs());
        let target = abs_tol.max(rel_tol * scale);
        if total_err <= target {
            return Ok((prefactor * sum_l, prefactor * sum_r));
        }
        if evals + 30 > max_evals {
            return Err(NegfPoisson3dError::SignedTerminalQuadratureNotConverged {
                evaluations: evals,
                error_estimate: prefactor * total_err,
            });
        }
        let Some(worst) = heap.pop() else {
            return Err(NegfPoisson3dError::SignedTerminalQuadratureNotConverged {
                evaluations: evals,
                error_estimate: prefactor * total_err,
            });
        };
        let mid = 0.5 * (worst.a + worst.b);
        if mid <= worst.a || mid >= worst.b {
            return Err(NegfPoisson3dError::SignedTerminalQuadratureNotConverged {
                evaluations: evals,
                error_estimate: prefactor * total_err,
            });
        }
        let left = eval_gk15_pair(worst.a, mid, &mut eval_fn, &mut evals)?;
        let right = eval_gk15_pair(mid, worst.b, &mut eval_fn, &mut evals)?;
        sum_l += left.val_l + right.val_l - worst.val_l;
        sum_r += left.val_r + right.val_r - worst.val_r;
        total_err = (total_err + left.err + right.err - worst.err).max(0.0);
        heap.push(left);
        heap.push(right);
    }
}

/// Compute the skew-symmetric steady-state device bond-current matrix
/// `J_{i -> j} = 2 * g_s * Im(H_{j, i} * rho_{i, j})` in Hartree atomic units
/// directly from the converged Hermitian `H_D^*` and Keldysh density matrix `rho^*`.
pub fn bond_current_matrix_au(
    h_device: &Mat<C64>,
    rho: &Mat<C64>,
    spin_degeneracy: u8,
) -> Mat<f64> {
    let n = h_device.nrows();
    let factor = 2.0 * f64::from(spin_degeneracy);
    Mat::from_fn(n, n, |i, j| {
        if i == j {
            0.0
        } else {
            factor * (h_device[(j, i)] * rho[(i, j)]).im
        }
    })
}

/// Total device bond current crossing a cut from `left_sites` into its
/// complement (`sum_{i in left_sites, j not in left_sites} J_{i -> j}`) in Hartree a.u.
pub fn bond_cut_current_au(bond_currents: &Mat<f64>, left_sites: &[usize]) -> f64 {
    let n = bond_currents.nrows();
    let mut in_left = vec![false; n];
    for &i in left_sites {
        if i < n {
            in_left[i] = true;
        }
    }
    let mut sum = 0.0_f64;
    for i in 0..n {
        if !in_left[i] {
            continue;
        }
        for j in 0..n {
            if !in_left[j] {
                sum += bond_currents[(i, j)];
            }
        }
    }
    sum
}

/// Maximum internal bond-current divergence `max_{i in interior} |sum_j J_{i->j}|`
/// over device sites that have zero direct coupling to either lead (`None` if no
/// strictly interior site exists).
pub fn max_interior_bond_divergence_au(
    sys: KeldyshSystem<'_>,
    h_device: &Mat<C64>,
    rho: &Mat<C64>,
    spin_degeneracy: u8,
) -> Option<f64> {
    let n = h_device.nrows();
    let attached = match sys {
        KeldyshSystem::TwoTerminal(tt) => {
            let mut flags = vec![false; n];
            for (site, flag) in flags.iter_mut().enumerate() {
                let left_coupled =
                    (0..tt.v_left_device.nrows()).any(|r| tt.v_left_device[(r, site)].norm() > 0.0);
                let right_coupled = (0..tt.v_device_right.ncols())
                    .any(|c| tt.v_device_right[(site, c)].norm() > 0.0);
                *flag = left_coupled || right_coupled;
            }
            flags
        }
        KeldyshSystem::WideBand(wb) => {
            let mut flags = vec![false; n];
            for (site, flag) in flags.iter_mut().enumerate() {
                let left_coupled = (0..n).any(|j| {
                    wb.gamma_left[(site, j)].norm() > 0.0 || wb.gamma_left[(j, site)].norm() > 0.0
                });
                let right_coupled = (0..n).any(|j| {
                    wb.gamma_right[(site, j)].norm() > 0.0 || wb.gamma_right[(j, site)].norm() > 0.0
                });
                *flag = left_coupled || right_coupled;
            }
            flags
        }
    };

    let bonds = bond_current_matrix_au(h_device, rho, spin_degeneracy);
    let mut max_div: Option<f64> = None;
    for (i, &is_attached) in attached.iter().enumerate() {
        if is_attached {
            continue;
        }
        let div: f64 = (0..n).map(|j| bonds[(i, j)]).sum::<f64>().abs();
        max_div = Some(max_div.map_or(div, |cur| cur.max(div)));
    }
    max_div
}

const XGK: [f64; 8] = [
    0.991_455_371_120_812_6,
    0.949_107_912_342_758_5,
    0.864_864_423_359_769_1,
    0.741_531_185_599_394_5,
    0.586_087_235_467_691_1,
    0.405_845_151_377_397_2,
    0.207_784_955_007_898_5,
    0.0,
];

const WGK: [f64; 8] = [
    0.022_935_322_010_529_224,
    0.063_092_092_629_978_56,
    0.104_790_010_322_250_19,
    0.140_653_259_715_525_92,
    0.169_004_726_639_267_9,
    0.190_350_578_064_785_42,
    0.204_432_940_075_298_9,
    0.209_482_141_084_727_82,
];

const WG: [f64; 4] = [
    0.129_484_966_168_869_7,
    0.279_705_391_489_276_64,
    0.381_830_050_505_118_9,
    0.417_959_183_673_469_4,
];

#[derive(Clone, Copy, Debug)]
struct PairPanel {
    a: f64,
    b: f64,
    val_l: f64,
    val_r: f64,
    err: f64,
}

impl PartialEq for PairPanel {
    fn eq(&self, other: &Self) -> bool {
        self.err.to_bits() == other.err.to_bits()
    }
}
impl Eq for PairPanel {}

impl PartialOrd for PairPanel {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PairPanel {
    fn cmp(&self, other: &Self) -> Ordering {
        self.err.total_cmp(&other.err)
    }
}

fn eval_gk15_pair<F>(a: f64, b: f64, f: &mut F, evals: &mut usize) -> Result<PairPanel, GreensError>
where
    F: FnMut(f64) -> Result<(f64, f64), GreensError>,
{
    let mid = 0.5 * (a + b);
    let half = 0.5 * (b - a);
    let (fl_mid, fr_mid) = f(mid)?;
    *evals += 1;
    let mut gl = WG[3] * fl_mid;
    let mut gr = WG[3] * fr_mid;
    let mut kl = WGK[7] * fl_mid;
    let mut kr = WGK[7] * fr_mid;
    for j in 0..7 {
        let dx = half * XGK[j];
        let (fl_m, fr_m) = f(mid - dx)?;
        let (fl_p, fr_p) = f(mid + dx)?;
        *evals += 2;
        let sl = fl_m + fl_p;
        let sr = fr_m + fr_p;
        kl += WGK[j] * sl;
        kr += WGK[j] * sr;
        if j % 2 == 1 {
            gl += WG[j / 2] * sl;
            gr += WG[j / 2] * sr;
        }
    }
    let val_l = half * kl;
    let val_r = half * kr;
    let err_l = (half * (kl - gl)).abs();
    let err_r = (half * (kr - gr)).abs();
    Ok(PairPanel {
        a,
        b,
        val_l,
        val_r,
        err: err_l.max(err_r),
    })
}

type RealAxisBlocks = (Mat<C64>, Mat<C64>, Mat<C64>);

fn real_axis_blocks_with_extra(
    sys: KeldyshSystem<'_>,
    energy: f64,
    extra_absorbing_gamma: Option<&Mat<C64>>,
    s: &SolverSettings,
) -> Result<RealAxisBlocks, GreensError> {
    let neg_half_i = C64::new(0.0, -0.5);
    match sys {
        KeldyshSystem::WideBand(wb) => {
            let n = wb.device.nrows();
            let sigma = Mat::from_fn(n, n, |i, j| {
                let extra = extra_absorbing_gamma.map_or(C64::new(0.0, 0.0), |g3| g3[(i, j)]);
                neg_half_i * (wb.gamma_left[(i, j)] + wb.gamma_right[(i, j)] + extra)
            });
            let g = match resolvent(
                C64::new(energy, 0.0),
                &wb.device,
                &sigma,
                s.decimation.solve_residual_tol,
            ) {
                Ok(g) => g,
                Err(_) => resolvent(
                    C64::new(energy, s.eta),
                    &wb.device,
                    &sigma,
                    s.decimation.solve_residual_tol,
                )?,
            };
            Ok((g, wb.gamma_left.clone(), wb.gamma_right.clone()))
        }
        KeldyshSystem::TwoTerminal(tt) => {
            let z = C64::new(energy, s.eta);
            let gl =
                two_terminal::lead_surface_green(z, &tt.left.h00, &adjoint(&tt.left.h01), s)?.g;
            let gr = two_terminal::lead_surface_green(z, &tt.right.h00, &tt.right.h01, s)?.g;
            let sigma_l = &adjoint(&tt.v_left_device) * &gl * &tt.v_left_device;
            let sigma_r = &tt.v_device_right * &gr * &adjoint(&tt.v_device_right);
            let gamma_l = broadening(&sigma_l);
            let gamma_r = broadening(&sigma_r);
            let n = tt.device.nrows();
            let sigma = Mat::from_fn(n, n, |i, j| {
                let extra =
                    extra_absorbing_gamma.map_or(C64::new(0.0, 0.0), |g3| neg_half_i * g3[(i, j)]);
                sigma_l[(i, j)] + sigma_r[(i, j)] + extra
            });
            let g = resolvent(z, &tt.device, &sigma, s.decimation.solve_residual_tol)?;
            Ok((g, gamma_l, gamma_r))
        }
    }
}

/// Check that the supplied `delta_h` is Hermitian within `tol`.
pub fn check_projected_potential_hermitian(
    delta_h: &Mat<C64>,
    tol: f64,
) -> Result<(), NegfPoisson3dError> {
    check_hermitian("projected_delta_h", delta_h, tol)?;
    Ok(())
}
