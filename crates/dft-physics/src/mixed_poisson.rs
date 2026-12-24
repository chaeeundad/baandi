//! Standalone 3D mixed-boundary Poisson numerical kernel on orthorhombic grids
//! (Stage 4D-3D foundation, pure I/O-free physics in Hartree atomic units).
//!
//! Solves the constant-permittivity 3D Poisson equation
//!
//! ```text
//!   -nabla^2 phi(x, y, z) = (4 * pi / epsilon_r) * rho(x, y, z)
//! ```
//!
//! on an orthorhombic box with:
//! - **Periodic** boundary conditions in the transverse `(x, y)` plane, and
//! - **Dirichlet** electrode boundary planes at `z = z_0 = 0` (`k = 0`) and
//!   `z = z_{nz - 1} = L_z` (`k = nz - 1`).
//!
//! # Units and sign contract
//! All quantities use Hartree atomic units (`Bohr`, `Hartree`, elementary charge
//! `e = 1`, `4 * pi * epsilon_0 = 1`) and reuse [`dft_units::ElectrostaticPotentialHaPerE`]
//! and [`dft_units::ElectronPotentialEnergyHa`] so electrostatic potential and
//! electron potential energy cannot be silently conflated:
//! - `rho(x, y, z)` is **net electric charge density** `rho_ion - n_e` in `e / Bohr^3`.
//! - `phi(x, y, z)` is **electrostatic potential** in `Ha / (+1e)`, positive near
//!   positive net charge (`rho > 0`).
//! - `U_el(x, y, z) = -phi(x, y, z)` is **electron potential energy** in `Ha`
//!   (charge `-1e`), attractive (`U_el < 0`) near positive net charge and repulsive
//!   (`U_el > 0`) near excess electron density (`n_e > 0`, `rho = -n_e < 0`).
//! - Electric field is `E = -nabla phi` in `Ha / (e * Bohr)`.
//!
//! # Endpoint and grid convention
//! - Transverse periodic axes use BAANDI's standard FFT sampling:
//!   `x_i = i * dx` for `i = 0..nx` (`dx = L_x / nx`),
//!   `y_j = j * dy` for `j = 0..ny` (`dy = L_y / ny`).
//! - The Dirichlet `z` axis uses **inclusive boundary planes**
//!   ([`ZEndpointConvention::InclusiveDirichletPlanes`]):
//!   `z_k = k * dz` for `k = 0..nz` (`nz >= 3`, `dz = L_z / (nz - 1)`),
//!   with left electrode at `k = 0` (`z = 0`), interior planes at `k = 1..nz - 1`,
//!   and right electrode at `k = nz - 1` (`z = L_z`).
//! - Because `k = 0` and `k = nz - 1` are Dirichlet-clamped, source entries
//!   `rho[i, j, 0]` and `rho[i, j, nz - 1]` do not enter the interior discrete
//!   PDE (they are still checked for finiteness).
//!
//! # Discretization and solver
//! Uses a direct 2D periodic FFT in `(x, y)` (via `dft_numerics::RustFftPlan3d`)
//! coupled with exact 1D SPD tridiagonal (Thomas) solves along `z` for every
//! transverse Fourier mode `(m_x, m_y)` using the exact discrete 7-point
//! transverse eigenvalue
//!
//! ```text
//!   lambda_perp(m_x, m_y) = (4 / dx^2) * sin^2(pi * m_x / nx)
//!                         + (4 / dy^2) * sin^2(pi * m_y / ny).
//! ```
//!
//! This is the exact direct inverse of the 3D 7-point second-order finite-difference
//! Laplacian on the orthorhombic grid:
//! - strictly diagonally dominant SPD tridiagonal matrix per mode (no pivoting),
//! - discrete M-matrix maximum principle (no transverse Gibbs ringing),
//! - exact discrete real-space 7-point PDE residual and exact discrete Gauss's law
//!   flux conservation to floating-point roundoff, and
//! - second-order `O(h^2)` convergence to the continuous PDE in `(x, y, z)`.
//!
//! # Scope limit
//! This module provides **only** the standalone constant-permittivity mixed-boundary
//! Poisson kernel. It does not perform DFT or NEGF self-consistency, spatially
//! varying permittivity, gate-region interior Dirichlet masks, or MPI distribution.

use dft_geometry::Cell;
use dft_numerics::{Fft3d, FftError, RustFftPlan3d};
use dft_units::{Bohr, ElectronPotentialEnergyHa, ElectrostaticPotentialHaPerE};
use ndarray::{Array2, Array3};
use num_complex::Complex64;
use std::f64::consts::PI;
use thiserror::Error;

const FOUR_PI: f64 = 4.0 * PI;
/// Relative off-diagonal tolerance when validating an orthorhombic `Cell`.
const ORTHORHOMBIC_TOL: f64 = 1.0e-12;
/// Relative guard threshold for inverse-FFT imaginary roundoff on real fields.
const IMAGINARY_RESIDUAL_TOL_SCALE: f64 = 1.0e-10;

/// Explicit endpoint convention along the Dirichlet `z` axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZEndpointConvention {
    /// Nodes `k = 0..nz` (`nz >= 3`) lie at `z_k = k * dz` with `dz = L_z / (nz - 1)`.
    /// `k = 0` is the left electrode plane (`z = 0`), `k = 1..nz - 1` are the
    /// `nz - 2` interior planes, and `k = nz - 1` is the right electrode plane (`z = L_z`).
    InclusiveDirichletPlanes,
}

/// Typed fail-closed errors for the standalone 3D mixed-boundary Poisson kernel.
#[derive(Debug, Error)]
pub enum MixedPoissonError {
    #[error("invalid grid dimensions {dims:?}: {reason}")]
    InvalidGridDimensions {
        dims: [usize; 3],
        reason: &'static str,
    },
    #[error("grid dimensions {dims:?} exceed representable complex storage bounds")]
    GridTooLarge { dims: [usize; 3] },
    #[error("invalid {axis} length/spacing {value:e} Bohr: must be finite and strictly positive")]
    InvalidLength { axis: &'static str, value: f64 },
    #[error("grid scale produces non-finite or non-positive reciprocal spacing or volume")]
    UnrepresentableScale,
    #[error(
        "cell is not axis-aligned positive orthorhombic (max relative off-diagonal {max_rel_off_diag:.3e})"
    )]
    NonOrthorhombicCell { max_rel_off_diag: f64 },
    #[error("invalid relative permittivity {0:e}: must be finite and >= 1.0")]
    InvalidPermittivity(f64),
    #[error("non-finite value in {field}")]
    NonFinite { field: &'static str },
    #[error("negative electron number density {min_value:e} Bohr^-3 is not allowed")]
    NegativeElectronDensity { min_value: f64 },
    #[error("shape mismatch for {field}: expected {expected:?}, got {actual:?}")]
    ShapeMismatch {
        field: &'static str,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    #[error(
        "inverse 2D FFT produced non-negligible imaginary residual {max_imag:.3e} Ha/e (limit {tolerance:.3e} Ha/e)"
    )]
    ImaginaryResidual { max_imag: f64, tolerance: f64 },
    #[error("non-finite solver output encountered during {stage}")]
    NonFiniteOutput { stage: &'static str },
    #[error(transparent)]
    Fft(#[from] FftError),
}

/// Validated orthorhombic grid specification for periodic `(x, y)` and
/// Dirichlet `z` mixed-boundary Poisson solves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MixedPoissonGrid {
    dims: [usize; 3],
    spacing_bohr: [f64; 3],
    periodic_transverse_bohr: [f64; 2],
    dirichlet_span_z_bohr: f64,
}

impl MixedPoissonGrid {
    /// Construct a grid from explicit physical extents `[L_x, L_y, L_z]` in Bohr
    /// and grid counts `[nx, ny, nz]`.
    ///
    /// - `L_x`, `L_y` are the periodic transverse periods (`dx = L_x / nx`, `dy = L_y / ny`).
    /// - `L_z` is the **Dirichlet electrode-to-electrode span** between `z_0 = 0`
    ///   and `z_{nz - 1} = L_z`, so `dz = L_z / (nz - 1)`.
    pub fn new(lengths_bohr: [Bohr; 3], dims: [usize; 3]) -> Result<Self, MixedPoissonError> {
        validate_dims(dims)?;
        let [lx, ly, lz] = [lengths_bohr[0].0, lengths_bohr[1].0, lengths_bohr[2].0];
        validate_positive_finite("x", lx)?;
        validate_positive_finite("y", ly)?;
        validate_positive_finite("z", lz)?;
        let dx = lx / dims[0] as f64;
        let dy = ly / dims[1] as f64;
        let dz = lz / (dims[2] - 1) as f64;
        validate_derived_spacings([dx, dy, dz], [lx, ly], lz)?;
        Ok(Self {
            dims,
            spacing_bohr: [dx, dy, dz],
            periodic_transverse_bohr: [lx, ly],
            dirichlet_span_z_bohr: lz,
        })
    }

    /// Construct a grid from explicit uniform spacings `[dx, dy, dz]` in Bohr
    /// and grid counts `[nx, ny, nz]`.
    ///
    /// Sets `L_x = nx * dx`, `L_y = ny * dy`, and `L_z = (nz - 1) * dz`.
    pub fn from_spacing_bohr(
        spacing_bohr: [Bohr; 3],
        dims: [usize; 3],
    ) -> Result<Self, MixedPoissonError> {
        validate_dims(dims)?;
        let [dx, dy, dz] = [spacing_bohr[0].0, spacing_bohr[1].0, spacing_bohr[2].0];
        validate_positive_finite("dx", dx)?;
        validate_positive_finite("dy", dy)?;
        validate_positive_finite("dz", dz)?;
        let lx = dx * dims[0] as f64;
        let ly = dy * dims[1] as f64;
        let lz = dz * (dims[2] - 1) as f64;
        validate_derived_spacings([dx, dy, dz], [lx, ly], lz)?;
        Ok(Self {
            dims,
            spacing_bohr: [dx, dy, dz],
            periodic_transverse_bohr: [lx, ly],
            dirichlet_span_z_bohr: lz,
        })
    }

    /// Construct a grid whose node coordinates match an axis-aligned positive
    /// orthorhombic periodic DFT `Cell` with FFT grid `dims = [nx, ny, nz]`.
    ///
    /// Uses the periodic DFT spacings `dx = C_x / nx`, `dy = C_y / ny`,
    /// `dz = C_z / nz`, so node `(i, j, k)` coincides point-for-point with
    /// BAANDI's standard FFT grid `(i/nx, j/ny, k/nz)` and the inclusive
    /// Dirichlet electrode planes sit at `z_0 = 0` and
    /// `z_{nz - 1} = (nz - 1) * C_z / nz = C_z - dz`.
    pub fn from_orthorhombic_periodic_cell(
        cell: &Cell,
        dims: [usize; 3],
    ) -> Result<Self, MixedPoissonError> {
        validate_dims(dims)?;
        let cols = cell.lattice_columns_bohr();
        for row in &cols {
            if row.iter().any(|v| !v.is_finite()) {
                return Err(MixedPoissonError::NonFinite {
                    field: "cell.lattice_columns_bohr",
                });
            }
        }
        let diag = [cols[0][0], cols[1][1], cols[2][2]];
        if diag.iter().any(|&v| v <= 0.0) {
            return Err(MixedPoissonError::NonOrthorhombicCell {
                max_rel_off_diag: f64::INFINITY,
            });
        }
        let mut max_rel_off = 0.0_f64;
        for (i, row) in cols.iter().enumerate() {
            for (j, &val) in row.iter().enumerate() {
                if i != j {
                    let axis_scale = diag[i].min(diag[j]);
                    max_rel_off = max_rel_off.max(val.abs() / axis_scale);
                }
            }
        }
        if max_rel_off > ORTHORHOMBIC_TOL {
            return Err(MixedPoissonError::NonOrthorhombicCell {
                max_rel_off_diag: max_rel_off,
            });
        }
        Self::from_spacing_bohr(
            [
                Bohr(diag[0] / dims[0] as f64),
                Bohr(diag[1] / dims[1] as f64),
                Bohr(diag[2] / dims[2] as f64),
            ],
            dims,
        )
    }

    pub const fn dims(&self) -> [usize; 3] {
        self.dims
    }

    pub const fn interior_z_count(&self) -> usize {
        self.dims[2] - 2
    }

    pub const fn endpoint_convention(&self) -> ZEndpointConvention {
        ZEndpointConvention::InclusiveDirichletPlanes
    }

    pub const fn spacing_bohr(&self) -> [Bohr; 3] {
        [
            Bohr(self.spacing_bohr[0]),
            Bohr(self.spacing_bohr[1]),
            Bohr(self.spacing_bohr[2]),
        ]
    }

    pub const fn periodic_transverse_lengths_bohr(&self) -> [Bohr; 2] {
        [
            Bohr(self.periodic_transverse_bohr[0]),
            Bohr(self.periodic_transverse_bohr[1]),
        ]
    }

    /// Physical distance `L_z = (nz - 1) * dz` between the left (`k = 0`) and
    /// right (`k = nz - 1`) Dirichlet electrode planes.
    pub const fn dirichlet_span_z_bohr(&self) -> Bohr {
        Bohr(self.dirichlet_span_z_bohr)
    }

    /// Transverse cross-sectional area `A_perp = L_x * L_y` in `Bohr^2`.
    pub fn transverse_area_bohr2(&self) -> f64 {
        self.periodic_transverse_bohr[0] * self.periodic_transverse_bohr[1]
    }

    /// Single voxel volume `dx * dy * dz` in `Bohr^3`.
    pub fn voxel_volume_bohr3(&self) -> f64 {
        self.spacing_bohr[0] * self.spacing_bohr[1] * self.spacing_bohr[2]
    }

    /// Coordinate `x_i = i * dx` in Bohr (`None` if `i >= nx`).
    pub fn x_bohr(&self, i: usize) -> Option<Bohr> {
        (i < self.dims[0]).then(|| Bohr(i as f64 * self.spacing_bohr[0]))
    }

    /// Coordinate `y_j = j * dy` in Bohr (`None` if `j >= ny`).
    pub fn y_bohr(&self, j: usize) -> Option<Bohr> {
        (j < self.dims[1]).then(|| Bohr(j as f64 * self.spacing_bohr[1]))
    }

    /// Coordinate `z_k = k * dz` in Bohr (`None` if `k >= nz`).
    pub fn z_bohr(&self, k: usize) -> Option<Bohr> {
        (k < self.dims[2]).then(|| Bohr(k as f64 * self.spacing_bohr[2]))
    }
}

/// Net electric charge density `rho(x, y, z) = rho_ion - n_e` in `e / Bohr^3`.
///
/// Wrapping the source array makes the charge-sign convention explicit at every
/// call site and prevents passing raw electron number density `n_e > 0` with
/// the wrong sign.
#[derive(Debug, Clone, PartialEq)]
pub struct ChargeDensityGrid {
    net_charge_e_per_bohr3: Array3<f64>,
}

impl ChargeDensityGrid {
    /// Zero charge density (vacuum) on `grid`.
    pub fn zero(grid: &MixedPoissonGrid) -> Self {
        Self {
            net_charge_e_per_bohr3: Array3::zeros(grid.dims()),
        }
    }

    /// Construct directly from a signed **net electric charge density** `rho`
    /// in `e / Bohr^3` (`rho > 0` for positive charge, `rho < 0` for negative
    /// electronic charge). Rejects any non-finite entry.
    pub fn from_net_charge_e_per_bohr3(rho: Array3<f64>) -> Result<Self, MixedPoissonError> {
        if rho.iter().any(|v| !v.is_finite()) {
            return Err(MixedPoissonError::NonFinite {
                field: "charge_density",
            });
        }
        Ok(Self {
            net_charge_e_per_bohr3: rho,
        })
    }

    /// Construct from a nonnegative **electron number density** `n_e >= 0` in
    /// `Bohr^-3`, applying the electron charge sign `rho = -n_e` in `e / Bohr^3`.
    pub fn from_electron_number_density(n_e: &Array3<f64>) -> Result<Self, MixedPoissonError> {
        let mut min_val = 0.0_f64;
        for &v in n_e {
            if !v.is_finite() {
                return Err(MixedPoissonError::NonFinite {
                    field: "electron_number_density",
                });
            }
            if v < min_val {
                min_val = v;
            }
        }
        if min_val < 0.0 {
            return Err(MixedPoissonError::NegativeElectronDensity { min_value: min_val });
        }
        Ok(Self {
            net_charge_e_per_bohr3: n_e.mapv(|v| -v),
        })
    }

    /// Construct from a signed **electron number density difference** `delta_n_e`
    /// in `Bohr^-3` (for linearized or incremental `delta_n -> delta_phi -> delta_U_el`
    /// updates), applying `delta_rho = -delta_n_e` in `e / Bohr^3`.
    pub fn from_electron_density_delta(delta_n_e: &Array3<f64>) -> Result<Self, MixedPoissonError> {
        if delta_n_e.iter().any(|v| !v.is_finite()) {
            return Err(MixedPoissonError::NonFinite {
                field: "electron_density_delta",
            });
        }
        Ok(Self {
            net_charge_e_per_bohr3: delta_n_e.mapv(|v| -v),
        })
    }

    /// Construct total net charge density `rho = rho_ion - n_e` in `e / Bohr^3`
    /// from an ionic charge density `rho_ion` (`e / Bohr^3`) and a nonnegative
    /// electron number density `n_e >= 0` (`Bohr^-3`).
    pub fn from_ionic_and_electron_densities(
        rho_ion_e_per_bohr3: &Array3<f64>,
        n_e_per_bohr3: &Array3<f64>,
    ) -> Result<Self, MixedPoissonError> {
        if rho_ion_e_per_bohr3.shape() != n_e_per_bohr3.shape() {
            return Err(MixedPoissonError::ShapeMismatch {
                field: "electron_number_density",
                expected: rho_ion_e_per_bohr3.shape().to_vec(),
                actual: n_e_per_bohr3.shape().to_vec(),
            });
        }
        if rho_ion_e_per_bohr3.iter().any(|v| !v.is_finite()) {
            return Err(MixedPoissonError::NonFinite {
                field: "ionic_charge_density",
            });
        }
        let mut min_ne = 0.0_f64;
        for &v in n_e_per_bohr3 {
            if !v.is_finite() {
                return Err(MixedPoissonError::NonFinite {
                    field: "electron_number_density",
                });
            }
            if v < min_ne {
                min_ne = v;
            }
        }
        if min_ne < 0.0 {
            return Err(MixedPoissonError::NegativeElectronDensity { min_value: min_ne });
        }
        let net = Array3::from_shape_fn(rho_ion_e_per_bohr3.raw_dim(), |idx| {
            rho_ion_e_per_bohr3[idx] - n_e_per_bohr3[idx]
        });
        Self::from_net_charge_e_per_bohr3(net)
    }

    /// Borrow the underlying net electric charge density array (`e / Bohr^3`).
    pub fn as_array(&self) -> &Array3<f64> {
        &self.net_charge_e_per_bohr3
    }

    /// Grid shape `[nx, ny, nz]`.
    pub fn shape(&self) -> &[usize] {
        self.net_charge_e_per_bohr3.shape()
    }
}

/// Dirichlet boundary specification on the left (`k = 0`, `z = 0`) and right
/// (`k = nz - 1`, `z = L_z`) electrode planes, expressed in electrostatic
/// potential units (`Ha / (+1e)`).
#[derive(Debug, Clone, PartialEq)]
pub enum DirichletZBoundary {
    /// Spatially uniform planar electrodes with scalar potentials `phi_L`, `phi_R`.
    Uniform {
        left: ElectrostaticPotentialHaPerE,
        right: ElectrostaticPotentialHaPerE,
    },
    /// Spatially varying 2D electrode planes `phi_L(x, y)`, `phi_R(x, y)` of
    /// shape `[nx, ny]` in `Ha / (+1e)`.
    Planes {
        left: Array2<f64>,
        right: Array2<f64>,
    },
}

impl DirichletZBoundary {
    /// Uniform planar electrodes from explicit electrostatic potentials (`Ha / (+1e)`).
    pub fn uniform_potentials(
        left: ElectrostaticPotentialHaPerE,
        right: ElectrostaticPotentialHaPerE,
    ) -> Result<Self, MixedPoissonError> {
        if !left.0.is_finite() || !right.0.is_finite() {
            return Err(MixedPoissonError::NonFinite {
                field: "dirichlet_boundary",
            });
        }
        Ok(Self::Uniform { left, right })
    }

    /// Uniform planar electrodes from explicit electron potential energies
    /// `U_el = -phi` (`Ha`), converting via [`ElectronPotentialEnergyHa::to_electrostatic_potential`].
    pub fn uniform_electron_energies(
        left: ElectronPotentialEnergyHa,
        right: ElectronPotentialEnergyHa,
    ) -> Result<Self, MixedPoissonError> {
        Self::uniform_potentials(
            left.to_electrostatic_potential(),
            right.to_electrostatic_potential(),
        )
    }

    /// Spatially varying 2D electrode planes in `Ha / (+1e)`.
    pub fn planes_ha_per_e(
        left: Array2<f64>,
        right: Array2<f64>,
    ) -> Result<Self, MixedPoissonError> {
        if left.shape() != right.shape() {
            return Err(MixedPoissonError::ShapeMismatch {
                field: "dirichlet_right_plane",
                expected: left.shape().to_vec(),
                actual: right.shape().to_vec(),
            });
        }
        if left.iter().any(|v| !v.is_finite()) || right.iter().any(|v| !v.is_finite()) {
            return Err(MixedPoissonError::NonFinite {
                field: "dirichlet_boundary",
            });
        }
        Ok(Self::Planes { left, right })
    }

    /// Return a new boundary shifted by `+delta_phi` (`Ha / (+1e)`), corresponding
    /// to shifting electron potential energy `U_el` by `-delta_phi`.
    pub fn shifted(
        &self,
        delta_phi: ElectrostaticPotentialHaPerE,
    ) -> Result<Self, MixedPoissonError> {
        if !delta_phi.0.is_finite() {
            return Err(MixedPoissonError::NonFinite {
                field: "gauge_shift",
            });
        }
        match self {
            Self::Uniform { left, right } => Self::uniform_potentials(
                ElectrostaticPotentialHaPerE(left.0 + delta_phi.0),
                ElectrostaticPotentialHaPerE(right.0 + delta_phi.0),
            ),
            Self::Planes { left, right } => Self::planes_ha_per_e(
                left.mapv(|v| v + delta_phi.0),
                right.mapv(|v| v + delta_phi.0),
            ),
        }
    }

    fn validate_for_grid(&self, dims: [usize; 3]) -> Result<(), MixedPoissonError> {
        match self {
            Self::Uniform { left, right } => {
                if !left.0.is_finite() || !right.0.is_finite() {
                    return Err(MixedPoissonError::NonFinite {
                        field: "dirichlet_boundary",
                    });
                }
                Ok(())
            }
            Self::Planes { left, right } => {
                let expected = [dims[0], dims[1]];
                if left.shape() != expected {
                    return Err(MixedPoissonError::ShapeMismatch {
                        field: "dirichlet_left_plane",
                        expected: expected.to_vec(),
                        actual: left.shape().to_vec(),
                    });
                }
                if right.shape() != expected {
                    return Err(MixedPoissonError::ShapeMismatch {
                        field: "dirichlet_right_plane",
                        expected: expected.to_vec(),
                        actual: right.shape().to_vec(),
                    });
                }
                if left.iter().any(|v| !v.is_finite()) || right.iter().any(|v| !v.is_finite()) {
                    return Err(MixedPoissonError::NonFinite {
                        field: "dirichlet_boundary",
                    });
                }
                Ok(())
            }
        }
    }

    #[inline]
    fn left_value(&self, i: usize, j: usize) -> f64 {
        match self {
            Self::Uniform { left, .. } => left.0,
            Self::Planes { left, .. } => left[[i, j]],
        }
    }

    #[inline]
    fn right_value(&self, i: usize, j: usize) -> f64 {
        match self {
            Self::Uniform { right, .. } => right.0,
            Self::Planes { right, .. } => right[[i, j]],
        }
    }
}

/// Independent real-space diagnostics computed on every solved potential field.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MixedPoissonDiagnostics {
    /// Maximum absolute real-space 7-point discrete PDE residual over all
    /// interior nodes `k = 1..nz - 1`, in `Ha / (e * Bohr^2)`:
    /// `max |(-nabla_h^2 phi)_{i,j,k} - (4 * pi / eps_r) * rho_{i,j,k}|`.
    pub max_discrete_residual_ha_per_e_bohr2: f64,
    /// Maximum absolute deviation on the Dirichlet boundary planes `k = 0` and
    /// `k = nz - 1`, in `Ha / e`.
    pub max_boundary_error_ha_per_e: f64,
    /// Maximum absolute imaginary component discarded after the inverse 2D FFT,
    /// in `Ha / e`.
    pub max_fft_imaginary_residual_ha_per_e: f64,
    /// Discrete electric flux through the left half-plane `z_{1/2}`:
    /// `Phi_L = sum_{i,j} E_{z,L}(i,j) * dx * dy`, with
    /// `E_{z,L} = -(phi[i,j,1] - phi[i,j,0]) / dz`, in `Ha * Bohr / e`.
    pub left_boundary_flux_ha_bohr_per_e: f64,
    /// Discrete electric flux through the right half-plane `z_{nz - 3/2}`:
    /// `Phi_R = sum_{i,j} E_{z,R}(i,j) * dx * dy`, with
    /// `E_{z,R} = -(phi[i,j,nz-1] - phi[i,j,nz-2]) / dz`, in `Ha * Bohr / e`.
    pub right_boundary_flux_ha_bohr_per_e: f64,
    /// Total net electric charge enclosed in the interior control volume
    /// `k = 1..nz - 1`: `Q_int = dx * dy * dz * sum_{i,j,k=1..nz-1} rho[i,j,k]`, in `e`.
    pub interior_charge_e: f64,
    /// Absolute discrete Gauss-law flux balance error:
    /// `|(Phi_R - Phi_L) - (4 * pi / eps_r) * Q_int|`, in `Ha * Bohr / e`.
    pub gauss_flux_balance_error: f64,
}

/// Solution of the 3D mixed-boundary constant-permittivity Poisson equation.
#[derive(Debug, Clone, PartialEq)]
pub struct MixedPoissonSolution {
    grid: MixedPoissonGrid,
    relative_permittivity: f64,
    electrostatic_potential_ha_per_e: Array3<f64>,
    diagnostics: MixedPoissonDiagnostics,
}

impl MixedPoissonSolution {
    pub const fn grid(&self) -> MixedPoissonGrid {
        self.grid
    }

    pub const fn relative_permittivity(&self) -> f64 {
        self.relative_permittivity
    }

    /// Borrow the electrostatic potential `phi(x, y, z)` in `Ha / (+1e)`.
    pub fn electrostatic_potential_ha_per_e(&self) -> &Array3<f64> {
        &self.electrostatic_potential_ha_per_e
    }

    /// Typed electrostatic potential `phi` at grid node `(i, j, k)` (`Ha / (+1e)`).
    pub fn potential_at(
        &self,
        i: usize,
        j: usize,
        k: usize,
    ) -> Option<ElectrostaticPotentialHaPerE> {
        self.electrostatic_potential_ha_per_e
            .get((i, j, k))
            .copied()
            .map(ElectrostaticPotentialHaPerE)
    }

    /// Compute the electron potential energy `U_el(x, y, z) = -phi(x, y, z)` in
    /// `Ha` for an electron of charge `-1e`, ready to add to a Kohn-Sham local
    /// potential `V_eff(r)`.
    pub fn electron_potential_energy_ha(&self) -> Array3<f64> {
        self.electrostatic_potential_ha_per_e
            .mapv(|phi| ElectrostaticPotentialHaPerE(phi).to_electron_energy().0)
    }

    /// Typed electron potential energy `U_el = -phi` at grid node `(i, j, k)` (`Ha`).
    pub fn electron_energy_at(
        &self,
        i: usize,
        j: usize,
        k: usize,
    ) -> Option<ElectronPotentialEnergyHa> {
        self.potential_at(i, j, k)
            .map(ElectrostaticPotentialHaPerE::to_electron_energy)
    }

    /// Independent real-space PDE residual and Gauss-law diagnostics.
    pub const fn diagnostics(&self) -> MixedPoissonDiagnostics {
        self.diagnostics
    }
}

/// Reusable direct solver for the orthorhombic constant-permittivity 3D
/// mixed-boundary Poisson equation (2D periodic FFT + 1D SPD Thomas solve).
pub struct MixedPoissonSolver {
    grid: MixedPoissonGrid,
    relative_permittivity: f64,
    fft_xy: RustFftPlan3d,
    /// Discrete 7-point transverse eigenvalues `lambda_perp[ix * ny + iy]` in `Bohr^-2`.
    lambda_perp: Vec<f64>,
    plane_in: Array3<Complex64>,
    plane_out: Array3<Complex64>,
    /// Contiguous `[mode_idx * nz + k]` spectral buffer (`mode_idx = ix * ny + iy`).
    spectral: Vec<Complex64>,
    thomas_w: Vec<f64>,
    thomas_y: Vec<Complex64>,
}

impl MixedPoissonSolver {
    /// Construct a reusable solver for `grid` and constant `relative_permittivity >= 1.0`.
    pub fn new(
        grid: MixedPoissonGrid,
        relative_permittivity: f64,
    ) -> Result<Self, MixedPoissonError> {
        if !relative_permittivity.is_finite() || relative_permittivity < 1.0 {
            return Err(MixedPoissonError::InvalidPermittivity(
                relative_permittivity,
            ));
        }
        let rhs_prefactor = FOUR_PI / relative_permittivity;
        if !rhs_prefactor.is_finite() || rhs_prefactor <= 0.0 {
            return Err(MixedPoissonError::InvalidPermittivity(
                relative_permittivity,
            ));
        }

        let [nx, ny, nz] = grid.dims();
        let n_modes = nx * ny;
        let total = n_modes * nz;
        let [dx, dy, _dz] = grid.spacing_bohr;
        let four_inv_dx2 = 4.0 / (dx * dx);
        let four_inv_dy2 = 4.0 / (dy * dy);

        // Symmetrize `m.min(n - m)` so conjugate modes `(m_x, m_y)` and
        // `(nx - m_x, ny - m_y)` receive bit-identical eigenvalues.
        let mut lambda_x = Vec::with_capacity(nx);
        for ix in 0..nx {
            let m = ix.min(nx - ix);
            let s = (PI * (m as f64) / (nx as f64)).sin();
            lambda_x.push(four_inv_dx2 * s * s);
        }
        let mut lambda_y = Vec::with_capacity(ny);
        for iy in 0..ny {
            let m = iy.min(ny - iy);
            let s = (PI * (m as f64) / (ny as f64)).sin();
            lambda_y.push(four_inv_dy2 * s * s);
        }
        let mut lambda_perp = Vec::with_capacity(n_modes);
        for &lx in &lambda_x {
            for &ly in &lambda_y {
                let sum = lx + ly;
                if !sum.is_finite() {
                    return Err(MixedPoissonError::UnrepresentableScale);
                }
                lambda_perp.push(sum);
            }
        }

        let fft_xy = RustFftPlan3d::new([nx, ny, 1])?;
        let interior = nz - 2;

        Ok(Self {
            grid,
            relative_permittivity,
            fft_xy,
            lambda_perp,
            plane_in: Array3::zeros((nx, ny, 1)),
            plane_out: Array3::zeros((nx, ny, 1)),
            spectral: vec![Complex64::default(); total],
            thomas_w: vec![0.0; interior],
            thomas_y: vec![Complex64::default(); interior],
        })
    }

    pub const fn grid(&self) -> MixedPoissonGrid {
        self.grid
    }

    pub const fn relative_permittivity(&self) -> f64 {
        self.relative_permittivity
    }

    /// Solve `-nabla_h^2 phi = (4 * pi / eps_r) * rho` on `self.grid` subject
    /// to periodic `(x, y)` and Dirichlet `z` boundary conditions `boundary`.
    pub fn solve(
        &mut self,
        charge_density: &ChargeDensityGrid,
        boundary: &DirichletZBoundary,
    ) -> Result<MixedPoissonSolution, MixedPoissonError> {
        let dims = self.grid.dims();
        let [nx, ny, nz] = dims;
        if charge_density.shape() != dims {
            return Err(MixedPoissonError::ShapeMismatch {
                field: "charge_density",
                expected: dims.to_vec(),
                actual: charge_density.shape().to_vec(),
            });
        }
        let rho = charge_density.as_array();
        if rho.iter().any(|v| !v.is_finite()) {
            return Err(MixedPoissonError::NonFinite {
                field: "charge_density",
            });
        }
        boundary.validate_for_grid(dims)?;

        let n_modes = nx * ny;
        let interior = nz - 2;
        let dz = self.grid.spacing_bohr[2];
        let inv_dz2 = 1.0 / (dz * dz);
        let rhs_scale = FOUR_PI / self.relative_permittivity;

        // Step 1: Forward 2D FFT of Dirichlet boundary planes (k = 0, nz - 1)
        // and interior source planes (k = 1..nz - 1) into contiguous mode-major storage.
        match boundary {
            DirichletZBoundary::Uniform { left, right } => {
                for mode in 0..n_modes {
                    self.spectral[mode * nz] = Complex64::default();
                    self.spectral[mode * nz + (nz - 1)] = Complex64::default();
                }
                self.spectral[0] = Complex64::new(left.0, 0.0);
                self.spectral[nz - 1] = Complex64::new(right.0, 0.0);
            }
            DirichletZBoundary::Planes { left, right } => {
                self.forward_plane_into_spectral(0, |i, j| left[[i, j]])?;
                self.forward_plane_into_spectral(nz - 1, |i, j| right[[i, j]])?;
            }
        }

        for k in 1..(nz - 1) {
            self.forward_plane_into_spectral(k, |i, j| rho[[i, j, k]])?;
        }

        // Step 2: Exact SPD tridiagonal Thomas solve along z for each transverse mode.
        // Equation for r = 0..interior (k = r + 1):
        //   -a * u[r - 1] + (2 * a + lambda_perp) * u[r] - a * u[r + 1] = b[r]
        // where a = 1 / dz^2, b[r] = (4 * pi / eps_r) * rho_hat[r + 1], plus
        // Dirichlet liftings a * phi_L_hat on r = 0 and a * phi_R_hat on r = interior - 1.
        for mode in 0..n_modes {
            let lambda = self.lambda_perp[mode];
            let diag = 2.0 * inv_dz2 + lambda;
            let base = mode * nz;
            let phi_l = self.spectral[base];
            let phi_r = self.spectral[base + (nz - 1)];

            // Forward elimination sweep.
            for r in 0..interior {
                let mut rhs = self.spectral[base + r + 1] * rhs_scale;
                if r == 0 {
                    rhs += phi_l * inv_dz2;
                }
                if r + 1 == interior {
                    rhs += phi_r * inv_dz2;
                }
                if r == 0 {
                    let inv_denom = 1.0 / diag;
                    self.thomas_w[0] = inv_dz2 * inv_denom;
                    self.thomas_y[0] = rhs * inv_denom;
                } else {
                    let denom = diag - inv_dz2 * self.thomas_w[r - 1];
                    let inv_denom = 1.0 / denom;
                    self.thomas_w[r] = inv_dz2 * inv_denom;
                    self.thomas_y[r] = (rhs + self.thomas_y[r - 1] * inv_dz2) * inv_denom;
                }
            }

            // Back substitution sweep directly into `spectral[base + 1..base + nz - 1]`.
            let last = self.thomas_y[interior - 1];
            self.spectral[base + interior] = last;
            for r in (0..(interior - 1)).rev() {
                let next = self.spectral[base + r + 2];
                self.spectral[base + r + 1] = self.thomas_y[r] + next * self.thomas_w[r];
            }
        }

        // Step 3: Inverse 2D FFT for each interior z plane; copy exact Dirichlet boundaries.
        let mut phi = Array3::<f64>::zeros((nx, ny, nz));
        for i in 0..nx {
            for j in 0..ny {
                phi[[i, j, 0]] = boundary.left_value(i, j);
                phi[[i, j, nz - 1]] = boundary.right_value(i, j);
            }
        }

        let mut max_imag = 0.0_f64;
        let mut max_abs_phi = 0.0_f64;
        for i in 0..nx {
            for j in 0..ny {
                max_abs_phi = max_abs_phi
                    .max(phi[[i, j, 0]].abs())
                    .max(phi[[i, j, nz - 1]].abs());
            }
        }

        for k in 1..(nz - 1) {
            for i in 0..nx {
                for j in 0..ny {
                    let mode = i * ny + j;
                    self.plane_in[[i, j, 0]] = self.spectral[mode * nz + k];
                }
            }
            self.fft_xy.to_real(&self.plane_in, &mut self.plane_out)?;
            for i in 0..nx {
                for j in 0..ny {
                    let z = self.plane_out[[i, j, 0]];
                    if !z.re.is_finite() || !z.im.is_finite() {
                        return Err(MixedPoissonError::NonFiniteOutput {
                            stage: "inverse_2d_fft",
                        });
                    }
                    phi[[i, j, k]] = z.re;
                    max_imag = max_imag.max(z.im.abs());
                    max_abs_phi = max_abs_phi.max(z.re.abs());
                }
            }
        }

        let imag_tol = IMAGINARY_RESIDUAL_TOL_SCALE * max_abs_phi.max(1.0);
        if max_imag > imag_tol {
            return Err(MixedPoissonError::ImaginaryResidual {
                max_imag,
                tolerance: imag_tol,
            });
        }

        // Step 4: Independent real-space 7-point residual & discrete Gauss-law check.
        let diagnostics = evaluate_diagnostics(
            &self.grid,
            self.relative_permittivity,
            rho,
            boundary,
            &phi,
            max_imag,
        )?;

        Ok(MixedPoissonSolution {
            grid: self.grid,
            relative_permittivity: self.relative_permittivity,
            electrostatic_potential_ha_per_e: phi,
            diagnostics,
        })
    }

    fn forward_plane_into_spectral<F>(
        &mut self,
        k: usize,
        mut sample: F,
    ) -> Result<(), MixedPoissonError>
    where
        F: FnMut(usize, usize) -> f64,
    {
        let [nx, ny, nz] = self.grid.dims();
        for i in 0..nx {
            for j in 0..ny {
                self.plane_in[[i, j, 0]] = Complex64::new(sample(i, j), 0.0);
            }
        }
        self.fft_xy
            .to_reciprocal(&self.plane_in, &mut self.plane_out)?;
        for i in 0..nx {
            for j in 0..ny {
                let mode = i * ny + j;
                self.spectral[mode * nz + k] = self.plane_out[[i, j, 0]];
            }
        }
        Ok(())
    }
}

/// One-shot convenience wrapper around [`MixedPoissonSolver::new`] and
/// [`MixedPoissonSolver::solve`].
pub fn solve_mixed_poisson(
    grid: MixedPoissonGrid,
    relative_permittivity: f64,
    charge_density: &ChargeDensityGrid,
    boundary: &DirichletZBoundary,
) -> Result<MixedPoissonSolution, MixedPoissonError> {
    let mut solver = MixedPoissonSolver::new(grid, relative_permittivity)?;
    solver.solve(charge_density, boundary)
}

/// Apply the independent real-space 7-point negative Laplacian `-nabla_h^2 phi`
/// at every interior node `k = 1..nz - 1` (setting `k = 0` and `k = nz - 1` to `0.0`).
///
/// Exposed for independent residual and operator checks.
pub fn apply_discrete_neg_laplacian_interior(
    grid: &MixedPoissonGrid,
    phi_ha_per_e: &Array3<f64>,
) -> Result<Array3<f64>, MixedPoissonError> {
    let dims = grid.dims();
    let [nx, ny, nz] = dims;
    if phi_ha_per_e.shape() != dims {
        return Err(MixedPoissonError::ShapeMismatch {
            field: "phi",
            expected: dims.to_vec(),
            actual: phi_ha_per_e.shape().to_vec(),
        });
    }
    if phi_ha_per_e.iter().any(|v| !v.is_finite()) {
        return Err(MixedPoissonError::NonFinite { field: "phi" });
    }
    let [dx, dy, dz] = grid.spacing_bohr;
    let inv_dx2 = 1.0 / (dx * dx);
    let inv_dy2 = 1.0 / (dy * dy);
    let inv_dz2 = 1.0 / (dz * dz);

    let mut out = Array3::<f64>::zeros((nx, ny, nz));
    for i in 0..nx {
        let im = (i + nx - 1) % nx;
        let ip = (i + 1) % nx;
        for j in 0..ny {
            let jm = (j + ny - 1) % ny;
            let jp = (j + 1) % ny;
            for k in 1..(nz - 1) {
                let c = phi_ha_per_e[[i, j, k]];
                let dxx = (phi_ha_per_e[[im, j, k]] - 2.0 * c + phi_ha_per_e[[ip, j, k]]) * inv_dx2;
                let dyy = (phi_ha_per_e[[i, jm, k]] - 2.0 * c + phi_ha_per_e[[i, jp, k]]) * inv_dy2;
                let dzz =
                    (phi_ha_per_e[[i, j, k - 1]] - 2.0 * c + phi_ha_per_e[[i, j, k + 1]]) * inv_dz2;
                let val = -(dxx + dyy + dzz);
                if !val.is_finite() {
                    return Err(MixedPoissonError::NonFiniteOutput {
                        stage: "discrete_neg_laplacian",
                    });
                }
                out[[i, j, k]] = val;
            }
        }
    }
    Ok(out)
}

fn evaluate_diagnostics(
    grid: &MixedPoissonGrid,
    relative_permittivity: f64,
    rho: &Array3<f64>,
    boundary: &DirichletZBoundary,
    phi: &Array3<f64>,
    max_imag: f64,
) -> Result<MixedPoissonDiagnostics, MixedPoissonError> {
    let [nx, ny, nz] = grid.dims();
    let [dx, dy, dz] = grid.spacing_bohr;
    let inv_dz = 1.0 / dz;
    let da = dx * dy;
    let dv = da * dz;
    let rhs_scale = FOUR_PI / relative_permittivity;

    let neg_lap = apply_discrete_neg_laplacian_interior(grid, phi)?;

    let mut max_residual = 0.0_f64;
    let mut interior_charge_sum = 0.0_f64;
    for i in 0..nx {
        for j in 0..ny {
            for k in 1..(nz - 1) {
                let r = (neg_lap[[i, j, k]] - rhs_scale * rho[[i, j, k]]).abs();
                if !r.is_finite() {
                    return Err(MixedPoissonError::NonFiniteOutput {
                        stage: "discrete_residual",
                    });
                }
                max_residual = max_residual.max(r);
                interior_charge_sum += rho[[i, j, k]];
            }
        }
    }

    let mut max_bc_err = 0.0_f64;
    let mut left_flux_sum = 0.0_f64;
    let mut right_flux_sum = 0.0_f64;
    for i in 0..nx {
        for j in 0..ny {
            let err_l = (phi[[i, j, 0]] - boundary.left_value(i, j)).abs();
            let err_r = (phi[[i, j, nz - 1]] - boundary.right_value(i, j)).abs();
            max_bc_err = max_bc_err.max(err_l).max(err_r);

            // E_z = -d phi / dz at left half-plane z_{1/2} and right half-plane z_{nz - 3/2}.
            let ez_left = -(phi[[i, j, 1]] - phi[[i, j, 0]]) * inv_dz;
            let ez_right = -(phi[[i, j, nz - 1]] - phi[[i, j, nz - 2]]) * inv_dz;
            left_flux_sum += ez_left;
            right_flux_sum += ez_right;
        }
    }

    let left_boundary_flux = left_flux_sum * da;
    let right_boundary_flux = right_flux_sum * da;
    let interior_charge_e = interior_charge_sum * dv;
    let gauss_flux_balance_error =
        ((right_boundary_flux - left_boundary_flux) - rhs_scale * interior_charge_e).abs();

    if !left_boundary_flux.is_finite()
        || !right_boundary_flux.is_finite()
        || !interior_charge_e.is_finite()
        || !gauss_flux_balance_error.is_finite()
    {
        return Err(MixedPoissonError::NonFiniteOutput {
            stage: "gauss_flux_diagnostics",
        });
    }

    Ok(MixedPoissonDiagnostics {
        max_discrete_residual_ha_per_e_bohr2: max_residual,
        max_boundary_error_ha_per_e: max_bc_err,
        max_fft_imaginary_residual_ha_per_e: max_imag,
        left_boundary_flux_ha_bohr_per_e: left_boundary_flux,
        right_boundary_flux_ha_bohr_per_e: right_boundary_flux,
        interior_charge_e,
        gauss_flux_balance_error,
    })
}

fn validate_dims(dims: [usize; 3]) -> Result<(), MixedPoissonError> {
    let [nx, ny, nz] = dims;
    if nx == 0 || ny == 0 {
        return Err(MixedPoissonError::InvalidGridDimensions {
            dims,
            reason: "transverse periodic dimensions nx and ny must be >= 1",
        });
    }
    if nz < 3 {
        return Err(MixedPoissonError::InvalidGridDimensions {
            dims,
            reason: "Dirichlet z dimension nz must be >= 3 (two boundary planes plus >= 1 interior plane)",
        });
    }
    let total = nx
        .checked_mul(ny)
        .and_then(|xy| xy.checked_mul(nz))
        .ok_or(MixedPoissonError::GridTooLarge { dims })?;
    if total > isize::MAX as usize / std::mem::size_of::<Complex64>() {
        return Err(MixedPoissonError::GridTooLarge { dims });
    }
    Ok(())
}

fn validate_positive_finite(axis: &'static str, value: f64) -> Result<(), MixedPoissonError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(MixedPoissonError::InvalidLength { axis, value });
    }
    Ok(())
}

fn validate_derived_spacings(
    spacing: [f64; 3],
    transverse: [f64; 2],
    span_z: f64,
) -> Result<(), MixedPoissonError> {
    let [dx, dy, dz] = spacing;
    let inv_dx2 = 1.0 / (dx * dx);
    let inv_dy2 = 1.0 / (dy * dy);
    let inv_dz2 = 1.0 / (dz * dz);
    let max_diag = 2.0 * inv_dz2 + 4.0 * inv_dx2 + 4.0 * inv_dy2;
    let checks = [
        dx,
        dy,
        dz,
        transverse[0],
        transverse[1],
        span_z,
        inv_dx2,
        inv_dy2,
        inv_dz2,
        4.0 * inv_dx2,
        4.0 * inv_dy2,
        2.0 * inv_dz2,
        max_diag,
        dx * dy,
        dx * dy * dz,
        transverse[0] * transverse[1],
    ];
    if checks.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return Err(MixedPoissonError::UnrepresentableScale);
    }
    Ok(())
}
