//! Physics operators for DFT-CES and DFT-CES2 mean-field QM/MM coupling
//! (ADRs 0064 & 0068).
//!
//! Pure, I/O-free grid operators in Hartree atomic units (`Bohr`, `Hartree`, `e`):
//! - Periodic Cloud-In-Cell (CIC / inverse trilinear) charge and species-number gridding.
//! - Periodic trilinear grid interpolation and exact Cartesian gradients on arbitrary
//!   orthorhombic or triclinic cells (exact inner-product adjoint of CIC deposition).
//! - Spectral periodic Gaussian smearing/blurring (`exp(-sigma^2 * G^2 / 2)`) with
//!   even-axis Nyquist modes zeroed so real fields stay strictly real and integral-conserving.
//! - DFT-CES2 Pauli repulsion species parameters (`a_b` in `Ha * Bohr^3`, polarizability
//!   `alpha_b` in `Bohr^3`, Gaussian radius `sigma_b = ((2/pi)^(1/2) * alpha_b / 3)^(1/3)`),
//!   QM electric-field squared grid `|E_QM|^2` for 2nd-order MM induction
//!   (`U_ind = -1/2 * alpha_b * |E_QM|^2`, `F_ind = +1/2 * alpha_b * grad(|E_QM|^2)`),
//!   and spectral bound charge `rho_bound = -div(P)`.
//! - Double-counting-free mean-field energy ledger (`CesEnergyLedger`) and linear grid mixing.
//!
//! # Method references
//! Published equations and coupling conventions:
//! - H.-K. Lim, H. Lee, H. Kim, *J. Chem. Theory Comput.* **2016**, 12(10), 5088–5099
//!   (`doi:10.1021/acs.jctc.6b00469`, DFT-CES; audited repo `SeungJay/DFT-CES`
//!   `main` @ `08f2242106c0eb4af90c40228c1c986b27353b3e`, non-QE files
//!   `README.md`, `DFT-CES_MD/v. 11Aug17/{License,grid.cpp,fix_gridforce.cpp}`).
//! - T. Jang, S.-J. Shin, H.-K. Lim, W. A. Goddard III, H. Kim, *JACS Au* **2025**,
//!   5(4), 2047–2058 (`doi:10.1021/jacsau.5c00176`, DFT-CES2; audited repo
//!   `dft-ces/dft-ces2` `main` @ `71b163934b0ba4218f7425fb406e86652504e76d`, non-QE files
//!   `README.md`, `example/{qmmm_dftces2.sh,base.in.lammps}`, `lammps-2Aug2023.patch`,
//!   `tools/1-cube/cube_dip_parse.c`, `tools/3-poisson/dipc2.cpp`).
//!
//! Full provenance and sign/unit audit:
//! `docs/research/extensible-dft/dft-ces-provenance-and-lammps-contract.md`.

use crate::{
    embedding::{CesGridInput, EmbeddingError},
    solvation::cavity::{is_even_nyquist, skew_adjoint_g_cart},
};
use dft_geometry::Cell;
use dft_numerics::{Fft3d, FftPlan3d};
use ndarray::Array3;
use num_complex::Complex64;
use std::f64::consts::{PI, TAU};

/// Mean-field QM/MM coupling formulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CesMode {
    /// Original DFT-CES (Lim et al., *JCTC* 2016): electrostatic mean-field coupling
    /// (`phi_QM` -> MD electrostatic grid forces; `<rho_MM>` -> QM Poisson potential).
    DftCes,
    /// DFT-CES2 (Jang et al., *JACS Au* 2025): electrostatic coupling + 2nd-order MM
    /// induced polarization (`alpha_b`, `rho_bound = -div P`) + QM/MM Pauli exchange-repulsion
    /// (`a_b`, `sigma_b = ((2/pi)^(1/2) * alpha_b / 3)^(1/3)`).
    DftCes2,
}

/// Physical unit tag carried by an in-memory QM↔MM 3D scalar grid.
///
/// Mismatched units fail closed in [`CesScalarGrid::validate_against`] and are never silently
/// rescaled or converted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CesGridUnit {
    /// Zero-mean QM electrostatic potential `phi_QM(r)` in `Ha / e` (+1e probe charge).
    HartreePerE,
    /// QM valence electron number density `n_QM(r)` in `Bohr^-3` (`>= 0`).
    ElectronsPerBohr3,
    /// Time-averaged MM electric charge density `<rho_MM(r)>` in `e / Bohr^3` (positive = positive charge).
    ChargePerBohr3,
    /// MM-derived Pauli / external electron potential energy `V_Pauli(r)` in `Ha`.
    Hartree,
}

impl CesGridUnit {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HartreePerE => "Ha/e",
            Self::ElectronsPerBohr3 => "electrons/Bohr^3",
            Self::ChargePerBohr3 => "e/Bohr^3",
            Self::Hartree => "Ha",
        }
    }
}

/// Memory layout / axis ordering tag carried by an in-memory QM↔MM 3D scalar grid.
///
/// BAANDI FFT and CES kernels require [`CesGridAxisOrder::ZFastest`]. Mismatched axis orderings
/// fail closed in [`CesScalarGrid::validate_against`] and are never silently transposed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CesGridAxisOrder {
    /// C-order / Gaussian CUBE order: `idx(ix, iy, iz) = (ix * ny + iy) * nz + iz` (z fastest).
    ZFastest,
    /// Fortran / XSF order: `idx(ix, iy, iz) = (iz * ny + iy) * nx + ix` (x fastest).
    XFastest,
}

impl CesGridAxisOrder {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ZFastest => "C_z_fastest",
            Self::XFastest => "Fortran_x_fastest",
        }
    }
}

/// Tolerance in Bohr used when validating in-memory grid cell vectors and origins
/// (matching the strict `1e-10` Bohr check in `volumetric_out::read_cube`).
pub const CES_GRID_GEOMETRY_TOL_BOHR: f64 = 1.0e-10;

/// Explicit unit, cell, origin, dimensions, and axis-order metadata for a 3D periodic grid
/// exchanged in memory between QM and MM drivers.
#[derive(Debug, Clone, PartialEq)]
pub struct CesGridMetadata {
    pub unit: CesGridUnit,
    /// 3×3 periodic lattice matrix in Bohr (columns are lattice vectors `a1, a2, a3`, matching
    /// [`Cell::lattice_columns_bohr`]).
    pub cell_columns_bohr: [[f64; 3]; 3],
    /// Cartesian grid origin in Bohr (periodic FFT grids require `[0.0, 0.0, 0.0]`).
    pub origin_bohr: [f64; 3],
    /// Grid point counts `[nx, ny, nz]`.
    pub dims: [usize; 3],
    /// Flattened storage axis order.
    pub axis_order: CesGridAxisOrder,
}

impl CesGridMetadata {
    /// Construct standard BAANDI FFT-grid metadata (`origin = [0, 0, 0]`, `ZFastest`).
    pub fn for_cell(unit: CesGridUnit, cell: &Cell, dims: [usize; 3]) -> Self {
        Self {
            unit,
            cell_columns_bohr: cell.lattice_columns_bohr(),
            origin_bohr: [0.0, 0.0, 0.0],
            dims,
            axis_order: CesGridAxisOrder::ZFastest,
        }
    }
}

/// Typed, self-describing 3D periodic scalar grid exchanged in memory across the QM↔MM seam.
#[derive(Debug, Clone, PartialEq)]
pub struct CesScalarGrid {
    pub meta: CesGridMetadata,
    pub values: Vec<f64>,
}

impl CesScalarGrid {
    /// Construct and validate a new `ZFastest`, zero-origin grid on `cell` and `dims`.
    pub fn new_for_cell(
        field_name: &'static str,
        unit: CesGridUnit,
        cell: &Cell,
        dims: [usize; 3],
        values: Vec<f64>,
    ) -> Result<Self, EmbeddingError> {
        let grid = Self {
            meta: CesGridMetadata::for_cell(unit, cell, dims),
            values,
        };
        grid.validate_against(
            field_name,
            unit,
            cell,
            [0.0, 0.0, 0.0],
            dims,
            CesGridAxisOrder::ZFastest,
        )?;
        Ok(grid)
    }

    /// Strict fail-closed validation of unit, axis order, origin, cell, dimensions, length, and
    /// finiteness. Never silently converts units, shifts origins, rescales cells, or transposes axes.
    pub fn validate_against(
        &self,
        field_name: &'static str,
        expected_unit: CesGridUnit,
        expected_cell: &Cell,
        expected_origin_bohr: [f64; 3],
        expected_dims: [usize; 3],
        expected_axis_order: CesGridAxisOrder,
    ) -> Result<(), EmbeddingError> {
        if self.meta.unit != expected_unit {
            return Err(EmbeddingError::GridUnitMismatch {
                field: field_name,
                expected: expected_unit.as_str(),
                actual: self.meta.unit.as_str(),
            });
        }
        if self.meta.axis_order != expected_axis_order {
            return Err(EmbeddingError::GridAxisOrderMismatch {
                field: field_name,
                expected: expected_axis_order.as_str(),
                actual: self.meta.axis_order.as_str(),
            });
        }
        if self.meta.origin_bohr.iter().any(|v| !v.is_finite()) {
            return Err(EmbeddingError::NonFinite("ces_grid.origin_bohr"));
        }
        let max_origin_diff = (0..3)
            .map(|a| (self.meta.origin_bohr[a] - expected_origin_bohr[a]).abs())
            .fold(0.0_f64, f64::max);
        if max_origin_diff > CES_GRID_GEOMETRY_TOL_BOHR {
            return Err(EmbeddingError::GridOriginMismatch {
                field: field_name,
                expected: expected_origin_bohr,
                actual: self.meta.origin_bohr,
                max_diff_bohr: max_origin_diff,
            });
        }
        let expected_cols = expected_cell.lattice_columns_bohr();
        let mut max_cell_diff = 0.0_f64;
        for (actual_row, expected_row) in self.meta.cell_columns_bohr.iter().zip(&expected_cols) {
            for (&actual, &expected) in actual_row.iter().zip(expected_row) {
                if !actual.is_finite() {
                    return Err(EmbeddingError::NonFinite("ces_grid.cell_columns_bohr"));
                }
                max_cell_diff = max_cell_diff.max((actual - expected).abs());
            }
        }
        if max_cell_diff > CES_GRID_GEOMETRY_TOL_BOHR {
            return Err(EmbeddingError::GridCellMismatch {
                field: field_name,
                max_diff_bohr: max_cell_diff,
            });
        }
        if self.meta.dims != expected_dims {
            return Err(EmbeddingError::GridDimensionMismatch {
                expected: expected_dims,
                actual: self.meta.dims,
            });
        }
        validate_grid_slice(&self.values, expected_dims, field_name)?;
        Ok(())
    }
}

/// Typed QM→MM in-memory grid payload (`phi_QM` in `Ha/e` and `n_QM` in `electrons/Bohr^3`).
#[derive(Debug, Clone, PartialEq)]
pub struct QmGridExchange {
    pub phi_qm: CesScalarGrid,
    pub n_qm: CesScalarGrid,
}

impl QmGridExchange {
    pub fn validate(&self, cell: &Cell, dims: [usize; 3]) -> Result<(), EmbeddingError> {
        self.phi_qm.validate_against(
            "phi_qm",
            CesGridUnit::HartreePerE,
            cell,
            [0.0, 0.0, 0.0],
            dims,
            CesGridAxisOrder::ZFastest,
        )?;
        self.n_qm.validate_against(
            "n_qm",
            CesGridUnit::ElectronsPerBohr3,
            cell,
            [0.0, 0.0, 0.0],
            dims,
            CesGridAxisOrder::ZFastest,
        )?;
        Ok(())
    }
}

/// Typed MM→QM in-memory grid payload (`<rho_MM>` in `e/Bohr^3` and optional `V_Pauli` in `Ha`).
#[derive(Debug, Clone, PartialEq)]
pub struct MmGridExchange {
    pub rho_mm: CesScalarGrid,
    pub v_pauli: Option<CesScalarGrid>,
}

impl MmGridExchange {
    pub fn validate(&self, cell: &Cell, dims: [usize; 3]) -> Result<(), EmbeddingError> {
        self.rho_mm.validate_against(
            "rho_mm",
            CesGridUnit::ChargePerBohr3,
            cell,
            [0.0, 0.0, 0.0],
            dims,
            CesGridAxisOrder::ZFastest,
        )?;
        if let Some(vp) = &self.v_pauli {
            vp.validate_against(
                "v_pauli",
                CesGridUnit::Hartree,
                cell,
                [0.0, 0.0, 0.0],
                dims,
                CesGridAxisOrder::ZFastest,
            )?;
        }
        Ok(())
    }

    /// Validate against `(cell, dims)` and convert into the engine-level [`CesGridInput`].
    pub fn to_ces_grid_input(
        &self,
        cell: &Cell,
        dims: [usize; 3],
    ) -> Result<CesGridInput, EmbeddingError> {
        self.validate(cell, dims)?;
        let out = CesGridInput {
            dims,
            rho_mm_e_per_bohr3: self.rho_mm.values.clone(),
            v_pauli_ha: self.v_pauli.as_ref().map(|g| g.values.clone()),
        };
        out.validate(dims)?;
        Ok(out)
    }
}

/// Per-species DFT-CES2 Pauli repulsion and isotropic polarizability parameters
/// in Hartree atomic units (Jang et al., *JACS Au* 2025, 5, 2047–2058).
#[derive(Debug, Clone, PartialEq)]
pub struct PauliSpeciesParams {
    pub symbol: String,
    /// Pauli repulsion amplitude `a_b` in `Ha * Bohr^3` (`>= 0`).
    pub repulsion_a_ha_bohr3: f64,
    /// Isotropic atomic polarizability `alpha_b` in `Bohr^3` (`>= 0`).
    pub polarizability_alpha_bohr3: f64,
}

impl PauliSpeciesParams {
    pub fn validate(&self) -> Result<(), EmbeddingError> {
        if self.symbol.trim().is_empty() {
            return Err(EmbeddingError::InvalidParameter(
                "pauli species symbol must be nonempty",
            ));
        }
        if !self.repulsion_a_ha_bohr3.is_finite() || self.repulsion_a_ha_bohr3 < 0.0 {
            return Err(EmbeddingError::InvalidParameter(
                "pauli repulsion_a_ha_bohr3 must be finite and >= 0.0",
            ));
        }
        if !self.polarizability_alpha_bohr3.is_finite() || self.polarizability_alpha_bohr3 < 0.0 {
            return Err(EmbeddingError::InvalidParameter(
                "pauli polarizability_alpha_bohr3 must be finite and >= 0.0",
            ));
        }
        Ok(())
    }

    /// Gaussian convolution width `sigma_b = ((2/pi)^(1/2) * alpha_b / 3)^(1/3)` in Bohr.
    /// Returns `0.0` when `polarizability_alpha_bohr3 == 0.0`.
    pub fn pauli_radius_bohr(&self) -> f64 {
        if self.polarizability_alpha_bohr3 <= 0.0 {
            return 0.0;
        }
        (((2.0 / PI).sqrt() * self.polarizability_alpha_bohr3) / 3.0).cbrt()
    }

    /// Published DFT-CES2 species parameters (`a_b` in `Ha * Bohr^3`, `alpha_b` in `Bohr^3`)
    /// from Jang et al., *JACS Au* **2025**, 5(4), 2047–2058.
    pub fn published_ces2_defaults(symbol: &str) -> Option<Self> {
        let (rep_a, alpha) = match symbol {
            "H" => (1.381, 1.693),
            "O" => (15.56, 5.20),
            "N" => (10.51, 7.25),
            "S" => (3.39, 19.5),
            "C" => (5.15, 11.7),
            "P" => (4.374, 24.8),
            "Li" => (11.30, 0.193),
            "Na" => (24.82, 0.93),
            "K" => (23.51, 5.05),
            "Rb" => (19.26, 8.32),
            "Cs" => (11.23, 15.0),
            "He" => (23.78, 1.38),
            "Ne" => (22.01, 2.67),
            "Ar" => (11.08, 11.1),
            "Kr" => (7.617, 16.8),
            "Xe" => (4.532, 27.2),
            "F" => (2.600, 15.0),
            "Cl" => (2.694, 30.3),
            "Br" => (2.175, 42.8),
            "I" => (1.938, 61.7),
            _ => return None,
        };
        Some(Self {
            symbol: symbol.to_owned(),
            repulsion_a_ha_bohr3: rep_a,
            polarizability_alpha_bohr3: alpha,
        })
    }
}

fn validate_grid_dims(dims: [usize; 3]) -> Result<usize, EmbeddingError> {
    if dims.contains(&0) {
        return Err(EmbeddingError::InvalidParameter(
            "CES grid dimensions must be nonzero",
        ));
    }
    dims[0]
        .checked_mul(dims[1])
        .and_then(|n| n.checked_mul(dims[2]))
        .ok_or(EmbeddingError::Unrepresentable)
}

fn validate_grid_slice(
    field: &[f64],
    dims: [usize; 3],
    name: &'static str,
) -> Result<(), EmbeddingError> {
    let expected = validate_grid_dims(dims)?;
    if field.len() != expected {
        return Err(EmbeddingError::GridLengthMismatch {
            field: name,
            expected,
            actual: field.len(),
        });
    }
    if field.iter().any(|v| !v.is_finite()) {
        return Err(EmbeddingError::NonFinite(name));
    }
    Ok(())
}

/// Wrap a fractional coordinate into `[0.0, 1.0)` cleanly without negative-zero edge bugs.
#[inline]
fn wrap_unit(x: f64) -> f64 {
    let w = x.rem_euclid(1.0);
    if w >= 1.0 { 0.0 } else { w }
}

/// Decompose a wrapped fractional coordinate `s in [0, 1)` on an `n`-point periodic axis into
/// `(i0, i1, t)` where `t in [0, 1)`.
#[inline]
fn axis_bracket(frac: f64, n: usize) -> (usize, usize, f64) {
    let u = wrap_unit(frac) * (n as f64);
    let mut i0 = u.floor() as usize;
    if i0 >= n {
        i0 %= n;
    }
    let i1 = (i0 + 1) % n;
    let t = (u - (i0 as f64)).clamp(0.0, 1.0);
    (i0, i1, t)
}

#[inline]
fn grid_idx(ix: usize, iy: usize, iz: usize, ny: usize, nz: usize) -> usize {
    (ix * ny + iy) * nz + iz
}

/// Deposit a single weighted particle at `frac` into a C-order (`z`-fastest) 3D density grid
/// using periodic 8-vertex Cloud-In-Cell (inverse trilinear) assignment.
///
/// The caller provides `density_scale = weight / (voxel_vol_bohr3 * normalization_factor)`.
/// This routine performs zero heap allocations so it can be called inside MD callbacks.
#[inline]
pub fn accumulate_cic_in_place(
    grid: &mut [f64],
    dims: [usize; 3],
    frac: [f64; 3],
    density_scale: f64,
) {
    let [nx, ny, nz] = dims;
    let (ix0, ix1, tx) = axis_bracket(frac[0], nx);
    let (iy0, iy1, ty) = axis_bracket(frac[1], ny);
    let (iz0, iz1, tz) = axis_bracket(frac[2], nz);
    let wx0 = 1.0 - tx;
    let wy0 = 1.0 - ty;
    let wz0 = 1.0 - tz;

    grid[grid_idx(ix0, iy0, iz0, ny, nz)] += wx0 * wy0 * wz0 * density_scale;
    grid[grid_idx(ix1, iy0, iz0, ny, nz)] += tx * wy0 * wz0 * density_scale;
    grid[grid_idx(ix0, iy1, iz0, ny, nz)] += wx0 * ty * wz0 * density_scale;
    grid[grid_idx(ix1, iy1, iz0, ny, nz)] += tx * ty * wz0 * density_scale;
    grid[grid_idx(ix0, iy0, iz1, ny, nz)] += wx0 * wy0 * tz * density_scale;
    grid[grid_idx(ix1, iy0, iz1, ny, nz)] += tx * wy0 * tz * density_scale;
    grid[grid_idx(ix0, iy1, iz1, ny, nz)] += wx0 * ty * tz * density_scale;
    grid[grid_idx(ix1, iy1, iz1, ny, nz)] += tx * ty * tz * density_scale;
}

/// Deposit weighted sites (charges `q_a` in `e` or unit species weights `1.0`) onto the exact
/// periodic FFT grid via Cloud-In-Cell (inverse trilinear) gridding.
///
/// Returns density in `weight / Bohr^3` (C-order, `z`-fastest), satisfying exact integral
/// conservation `voxel_vol * sum(rho) == sum(weights) / supercell_factor`.
pub fn deposit_charges_cic(
    positions_frac: &[[f64; 3]],
    weights: &[f64],
    dims: [usize; 3],
    cell: &Cell,
    supercell_factor: usize,
) -> Result<Vec<f64>, EmbeddingError> {
    if positions_frac.len() != weights.len() {
        return Err(EmbeddingError::InvalidParameter(
            "positions_frac and weights must have equal length",
        ));
    }
    if supercell_factor == 0 {
        return Err(EmbeddingError::InvalidParameter(
            "supercell_factor must be >= 1",
        ));
    }
    let n_total = validate_grid_dims(dims)?;
    let voxel_vol = cell.volume_bohr3() / (n_total as f64);
    let inv_norm = 1.0 / (voxel_vol * (supercell_factor as f64));
    let mut grid = vec![0.0_f64; n_total];

    for (pos, &w) in positions_frac.iter().zip(weights.iter()) {
        if pos.iter().any(|v| !v.is_finite()) || !w.is_finite() {
            return Err(EmbeddingError::NonFinite("cic_deposit_site"));
        }
        accumulate_cic_in_place(&mut grid, dims, *pos, w * inv_norm);
    }
    Ok(grid)
}

/// Evaluate a periodic C-order (`z`-fastest) 3D scalar grid and its exact analytic Cartesian
/// gradient `grad_r f = A^{-T} grad_s f` at fractional coordinate `frac` using trilinear
/// interpolation.
///
/// Because this uses the identical 8-vertex trilinear weights as [`deposit_charges_cic`],
/// the grid-to-particle / particle-to-grid adjoint identity holds to machine precision.
pub fn sample_grid_trilinear_and_gradient(
    field: &[f64],
    dims: [usize; 3],
    cell: &Cell,
    frac: [f64; 3],
) -> Result<(f64, [f64; 3]), EmbeddingError> {
    let n_total = validate_grid_dims(dims)?;
    if field.len() != n_total {
        return Err(EmbeddingError::GridLengthMismatch {
            field: "trilinear_field",
            expected: n_total,
            actual: field.len(),
        });
    }
    if frac.iter().any(|v| !v.is_finite()) {
        return Err(EmbeddingError::NonFinite("trilinear_frac"));
    }

    let [nx, ny, nz] = dims;
    let (ix0, ix1, tx) = axis_bracket(frac[0], nx);
    let (iy0, iy1, ty) = axis_bracket(frac[1], ny);
    let (iz0, iz1, tz) = axis_bracket(frac[2], nz);
    let wx0 = 1.0 - tx;
    let wy0 = 1.0 - ty;
    let wz0 = 1.0 - tz;

    let f000 = field[grid_idx(ix0, iy0, iz0, ny, nz)];
    let f100 = field[grid_idx(ix1, iy0, iz0, ny, nz)];
    let f010 = field[grid_idx(ix0, iy1, iz0, ny, nz)];
    let f110 = field[grid_idx(ix1, iy1, iz0, ny, nz)];
    let f001 = field[grid_idx(ix0, iy0, iz1, ny, nz)];
    let f101 = field[grid_idx(ix1, iy0, iz1, ny, nz)];
    let f011 = field[grid_idx(ix0, iy1, iz1, ny, nz)];
    let f111 = field[grid_idx(ix1, iy1, iz1, ny, nz)];

    let val = wx0 * wy0 * wz0 * f000
        + tx * wy0 * wz0 * f100
        + wx0 * ty * wz0 * f010
        + tx * ty * wz0 * f110
        + wx0 * wy0 * tz * f001
        + tx * wy0 * tz * f101
        + wx0 * ty * tz * f011
        + tx * ty * tz * f111;

    // Fractional derivatives df/ds_alpha = N_alpha * df/du_alpha.
    let df_ds0 = (nx as f64)
        * (wy0 * wz0 * (f100 - f000)
            + ty * wz0 * (f110 - f010)
            + wy0 * tz * (f101 - f001)
            + ty * tz * (f111 - f011));
    let df_ds1 = (ny as f64)
        * (wx0 * wz0 * (f010 - f000)
            + tx * wz0 * (f110 - f100)
            + wx0 * tz * (f011 - f001)
            + tx * tz * (f111 - f101));
    let df_ds2 = (nz as f64)
        * (wx0 * wy0 * (f001 - f000)
            + tx * wy0 * (f101 - f100)
            + wx0 * ty * (f011 - f010)
            + tx * ty * (f111 - f110));

    // A^{-T} = B / (2*pi), where B has columns b_j = [Cartesian][j].
    let b = cell.reciprocal_columns_inverse_bohr();
    let inv_tau = 1.0 / TAU;
    let grad_cart = std::array::from_fn(|alpha| {
        inv_tau * (b[alpha][0] * df_ds0 + b[alpha][1] * df_ds1 + b[alpha][2] * df_ds2)
    });

    Ok((val, grad_cart))
}

/// Periodic spectral Gaussian convolution `(f * G_sigma)(r)` with normalized kernel
/// `G_sigma(G) = exp(-0.5 * sigma^2 * |G|^2)` (Bohr).
///
/// Even-axis Nyquist modes are zeroed to preserve real-valuedness on arbitrary skew cells.
/// `G = 0` is multiplied by `1.0`, conserving the exact cell integral `dV * sum(f)`.
pub fn gaussian_convolve_grid(
    field: &[f64],
    dims: [usize; 3],
    cell: &Cell,
    sigma_bohr: f64,
) -> Result<Vec<f64>, EmbeddingError> {
    validate_grid_slice(field, dims, "gaussian_convolve_field")?;
    if !sigma_bohr.is_finite() || sigma_bohr < 0.0 {
        return Err(EmbeddingError::InvalidParameter(
            "sigma_bohr must be finite and >= 0.0",
        ));
    }
    if sigma_bohr == 0.0 {
        return Ok(field.to_vec());
    }

    let n_total = dims[0] * dims[1] * dims[2];
    let mut plan = FftPlan3d::new(dims)?;
    let src = Array3::from_shape_vec(
        dims,
        field.iter().map(|&v| Complex64::new(v, 0.0)).collect(),
    )
    .map_err(|_| EmbeddingError::Unrepresentable)?;
    let mut fg = Array3::<Complex64>::zeros(dims);
    plan.to_reciprocal(&src, &mut fg)?;

    let b = cell.reciprocal_columns_inverse_bohr();
    let half_s2 = 0.5 * sigma_bohr * sigma_bohr;
    let fg_slice = fg.as_slice_mut().expect("standard C layout");
    for (flat_idx, val) in fg_slice.iter_mut().enumerate() {
        if is_even_nyquist(dims, flat_idx) {
            *val = Complex64::new(0.0, 0.0);
            continue;
        }
        let g = skew_adjoint_g_cart(dims, flat_idx, b);
        let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
        *val *= (-half_s2 * g2).exp();
    }

    let mut out_c = Array3::<Complex64>::zeros(dims);
    plan.to_real(&fg, &mut out_c)?;
    let mut out = Vec::with_capacity(n_total);
    let mut max_imag = 0.0_f64;
    for c in &out_c {
        out.push(c.re);
        max_imag = max_imag.max(c.im.abs());
    }
    if max_imag > 1.0e-9 {
        return Err(EmbeddingError::ImaginaryField { max_imag });
    }
    Ok(out)
}

/// Compute the spectral QM electric-field components `E_QM = -grad phi_QM` (`Ha / (e * Bohr)`)
/// and squared field magnitude `|E_QM|^2` (`Ha^2 / (e^2 * Bohr^2)`) on the exact FFT grid.
///
/// Used in DFT-CES2 2nd-order MM induction:
/// `U_ind = -1/2 * alpha_b * |E_QM(r)|^2`, `F_ind = +1/2 * alpha_b * grad(|E_QM|^2)`.
pub fn compute_electric_field_and_sq_grids(
    phi_qm_ha_per_e: &[f64],
    dims: [usize; 3],
    cell: &Cell,
) -> Result<([Vec<f64>; 3], Vec<f64>), EmbeddingError> {
    validate_grid_slice(phi_qm_ha_per_e, dims, "phi_qm_ha_per_e")?;
    let n_total = dims[0] * dims[1] * dims[2];
    let mut plan = FftPlan3d::new(dims)?;

    let phi_r = Array3::from_shape_vec(
        dims,
        phi_qm_ha_per_e
            .iter()
            .map(|&v| Complex64::new(v, 0.0))
            .collect(),
    )
    .map_err(|_| EmbeddingError::Unrepresentable)?;
    let mut phi_g = Array3::<Complex64>::zeros(dims);
    plan.to_reciprocal(&phi_r, &mut phi_g)?;
    let phi_g_slice = phi_g.as_slice().expect("standard C layout");
    let b = cell.reciprocal_columns_inverse_bohr();

    let mut e_comps = [
        vec![0.0_f64; n_total],
        vec![0.0_f64; n_total],
        vec![0.0_f64; n_total],
    ];
    for alpha in 0..3 {
        let mut eg = Array3::<Complex64>::zeros(dims);
        let eg_slice = eg.as_slice_mut().expect("standard C layout");
        for flat_idx in 1..n_total {
            if is_even_nyquist(dims, flat_idx) {
                continue;
            }
            let g = skew_adjoint_g_cart(dims, flat_idx, b);
            // E = -grad phi -> E(G) = -i * G * phi(G).
            eg_slice[flat_idx] = Complex64::new(0.0, -g[alpha]) * phi_g_slice[flat_idx];
        }
        let mut er = Array3::<Complex64>::zeros(dims);
        plan.to_real(&eg, &mut er)?;
        let mut max_imag = 0.0_f64;
        for (dst, c) in e_comps[alpha].iter_mut().zip(&er) {
            *dst = c.re;
            max_imag = max_imag.max(c.im.abs());
        }
        if max_imag > 1.0e-9 {
            return Err(EmbeddingError::ImaginaryField { max_imag });
        }
    }

    let mut e_sq = vec![0.0_f64; n_total];
    for idx in 0..n_total {
        let ex = e_comps[0][idx];
        let ey = e_comps[1][idx];
        let ez = e_comps[2][idx];
        e_sq[idx] = ex * ex + ey * ey + ez * ez;
    }
    Ok((e_comps, e_sq))
}

/// Compute the real-space central finite-difference QM electric field `E_FD(r) = -grad_FD phi_QM(r)`
/// (`Ha / (e * Bohr)`) on arbitrary orthorhombic or triclinic cells:
/// `E_FD,alpha(i) = -sum_j (B_{alpha,j} / (2*pi)) * (N_j / 2) * (phi(i + e_j) - phi(i - e_j))`.
///
/// This operator is the exact discrete transpose (adjoint) of [`bound_charge_from_polarization`]:
/// for any polarization field `P` on the same grid,
/// `sum_i phi[i] * (-div_FD P)[i] == -sum_{i,alpha} P_alpha[i] * E_FD,alpha[i]`.
/// Pairing trilinear interpolation of `E_FD` for MM induction (`U_ind = -1/2 * alpha * |E_FD_tri|^2`,
/// `P_eff = 1/2 * alpha * E_FD_tri`) with CIC deposition and central-FD `rho_bound = -div_FD P_eff`
/// makes the unsmeared (`charge_smearing_bohr == 0.0`) induction inner product
/// `int phi_QM * rho_bound dV` match `U_ind` identically to machine precision at fixed `phi_QM` on
/// every grid and cell geometry. When post-hoc Gaussian smearing (`charge_smearing_bohr > 0.0`) is
/// applied only to the QM-returned charge density `rho_mm`, exact equality does not hold because
/// `E_FD` is evaluated on the unsmeared `phi_QM`.
pub fn compute_electric_field_fd_grids(
    phi_qm_ha_per_e: &[f64],
    dims: [usize; 3],
    cell: &Cell,
) -> Result<[Vec<f64>; 3], EmbeddingError> {
    validate_grid_slice(phi_qm_ha_per_e, dims, "phi_qm_fd_efield")?;
    let [nx, ny, nz] = dims;
    let n_total = nx * ny * nz;
    let b = cell.reciprocal_columns_inverse_bohr();
    let inv_tau = 1.0 / TAU;
    // c[j][alpha] = -0.5 * N_j * (B[alpha][j] / (2*pi))
    let c: [[f64; 3]; 3] = std::array::from_fn(|j| {
        let half_nj = -0.5 * (dims[j] as f64) * inv_tau;
        std::array::from_fn(|alpha| half_nj * b[alpha][j])
    });

    let mut ex = vec![0.0_f64; n_total];
    let mut ey = vec![0.0_f64; n_total];
    let mut ez = vec![0.0_f64; n_total];

    for ix in 0..nx {
        let ixp = (ix + 1) % nx;
        let ixm = (ix + nx - 1) % nx;
        for iy in 0..ny {
            let iyp = (iy + 1) % ny;
            let iym = (iy + ny - 1) % ny;
            for iz in 0..nz {
                let izp = (iz + 1) % nz;
                let izm = (iz + nz - 1) % nz;

                let idx = grid_idx(ix, iy, iz, ny, nz);
                let dphi0 = phi_qm_ha_per_e[grid_idx(ixp, iy, iz, ny, nz)]
                    - phi_qm_ha_per_e[grid_idx(ixm, iy, iz, ny, nz)];
                let dphi1 = phi_qm_ha_per_e[grid_idx(ix, iyp, iz, ny, nz)]
                    - phi_qm_ha_per_e[grid_idx(ix, iym, iz, ny, nz)];
                let dphi2 = phi_qm_ha_per_e[grid_idx(ix, iy, izp, ny, nz)]
                    - phi_qm_ha_per_e[grid_idx(ix, iy, izm, ny, nz)];

                ex[idx] = c[0][0] * dphi0 + c[1][0] * dphi1 + c[2][0] * dphi2;
                ey[idx] = c[0][1] * dphi0 + c[1][1] * dphi1 + c[2][1] * dphi2;
                ez[idx] = c[0][2] * dphi0 + c[1][2] * dphi1 + c[2][2] * dphi2;
            }
        }
    }
    Ok([ex, ey, ez])
}

/// Compute the DFT-CES2 bound charge density `rho_bound(r) = -div P(r)` (`e / Bohr^3`)
/// from the time-averaged induced polarization density vector field `P = (Px, Py, Pz)`
/// (`e / Bohr^2`) via real-space first-order central finite differences (Jang et al.,
/// *JACS Au* 2025, Eqs. 17–18):
/// `rho_bound(i) = -sum_{alpha,j} (B_{alpha,j} / (2*pi)) * (N_j / 2) * (P_alpha(i + e_j) - P_alpha(i - e_j))`.
///
/// Compared to spectral `-i G . P(G)` differentiation, real-space central differencing
/// keeps strictly compact support around CIC-deposited induced dipoles (eliminating global
/// `(-1)^n / n` Gibbs ringing onto QM nuclei even at `charge_smearing_bohr = 0.0`), while
/// conserving exact global charge neutrality (`sum(rho_bound) == 0`) and exact local dipole
/// moment when evaluated in continuous (minimum-image unwrapped) coordinates relative to a
/// localized dipole center on arbitrary orthorhombic or triclinic cells.
pub fn bound_charge_from_polarization(
    polarization_e_per_bohr2: &[Vec<f64>; 3],
    dims: [usize; 3],
    cell: &Cell,
) -> Result<Vec<f64>, EmbeddingError> {
    for (idx, comp) in polarization_e_per_bohr2.iter().enumerate() {
        let name = match idx {
            0 => "polarization_x",
            1 => "polarization_y",
            _ => "polarization_z",
        };
        validate_grid_slice(comp, dims, name)?;
    }

    let [nx, ny, nz] = dims;
    let n_total = nx * ny * nz;
    let b = cell.reciprocal_columns_inverse_bohr();
    let inv_tau = 1.0 / TAU;
    // c[j][alpha] = -0.5 * N_j * (B[alpha][j] / (2*pi))
    let c: [[f64; 3]; 3] = std::array::from_fn(|j| {
        let half_nj = -0.5 * (dims[j] as f64) * inv_tau;
        std::array::from_fn(|alpha| half_nj * b[alpha][j])
    });

    let px = &polarization_e_per_bohr2[0];
    let py = &polarization_e_per_bohr2[1];
    let pz = &polarization_e_per_bohr2[2];
    let mut out = vec![0.0_f64; n_total];

    for ix in 0..nx {
        let ixp = (ix + 1) % nx;
        let ixm = (ix + nx - 1) % nx;
        for iy in 0..ny {
            let iyp = (iy + 1) % ny;
            let iym = (iy + ny - 1) % ny;
            for iz in 0..nz {
                let izp = (iz + 1) % nz;
                let izm = (iz + nz - 1) % nz;

                let idx = grid_idx(ix, iy, iz, ny, nz);
                let xp = grid_idx(ixp, iy, iz, ny, nz);
                let xm = grid_idx(ixm, iy, iz, ny, nz);
                let yp = grid_idx(ix, iyp, iz, ny, nz);
                let ym = grid_idx(ix, iym, iz, ny, nz);
                let zp = grid_idx(ix, iy, izp, ny, nz);
                let zm = grid_idx(ix, iy, izm, ny, nz);

                let d0 = c[0][0] * (px[xp] - px[xm])
                    + c[0][1] * (py[xp] - py[xm])
                    + c[0][2] * (pz[xp] - pz[xm]);
                let d1 = c[1][0] * (px[yp] - px[ym])
                    + c[1][1] * (py[yp] - py[ym])
                    + c[1][2] * (pz[yp] - pz[ym]);
                let d2 = c[2][0] * (px[zp] - px[zm])
                    + c[2][1] * (py[zp] - py[zm])
                    + c[2][2] * (pz[zp] - pz[zm]);
                out[idx] = d0 + d1 + d2;
            }
        }
    }
    Ok(out)
}

/// Build the DFT-CES2 repulsive Pauli potential `V_Pauli(r)` in Hartree on the QM FFT grid:
/// `V_Pauli(r) = sum_b a_b * (n_b^MM * G_{sigma_b})(r)`,
/// preserving the positive `G = 0` mean added directly to `V_eff(r)`.
pub fn build_ces2_mm_pauli_potential(
    species_number_densities: &[(&PauliSpeciesParams, &[f64])],
    dims: [usize; 3],
    cell: &Cell,
) -> Result<Vec<f64>, EmbeddingError> {
    let n_total = validate_grid_dims(dims)?;
    let mut v_pauli = vec![0.0_f64; n_total];
    for (params, n_b) in species_number_densities {
        params.validate()?;
        validate_grid_slice(n_b, dims, "species_number_density")?;
        if params.repulsion_a_ha_bohr3 == 0.0 {
            continue;
        }
        let blurred = gaussian_convolve_grid(n_b, dims, cell, params.pauli_radius_bohr())?;
        for (dst, &val) in v_pauli.iter_mut().zip(blurred.iter()) {
            *dst += params.repulsion_a_ha_bohr3 * val;
        }
    }
    Ok(v_pauli)
}

/// Linear grid mixing `out = (1 - beta) * prev + beta * curr`, returning `(mixed, max_abs_diff)`.
pub fn mix_grid_linear(
    previous: &[f64],
    current: &[f64],
    beta: f64,
) -> Result<(Vec<f64>, f64), EmbeddingError> {
    if previous.len() != current.len() {
        return Err(EmbeddingError::InvalidParameter(
            "previous and current grids must have identical length",
        ));
    }
    if !beta.is_finite() || beta <= 0.0 || beta > 1.0 {
        return Err(EmbeddingError::InvalidParameter(
            "mixing beta must be finite and in (0, 1]",
        ));
    }
    let mut out = Vec::with_capacity(previous.len());
    let mut max_diff = 0.0_f64;
    for (&p, &c) in previous.iter().zip(current.iter()) {
        if !p.is_finite() || !c.is_finite() {
            return Err(EmbeddingError::NonFinite("mix_grid_linear"));
        }
        let diff = (c - p).abs();
        if diff > max_diff {
            max_diff = diff;
        }
        out.push((1.0 - beta) * p + beta * c);
    }
    Ok((out, max_diff))
}

/// Double-counting-free mean-field energy ledger for one DFT-CES / DFT-CES2 outer iteration
/// (Hartree atomic units).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CesEnergyLedger {
    /// Total QM SCF energy including embedding terms (`E_QM^internal + E_ces^QM`).
    pub e_qm_embedded_ha: f64,
    /// QM-side embedding coupling energy (`E_el-MM + E_ion-MM + E_Pauli`).
    pub e_ces_qm_ha: f64,
    /// Double-counting-free internal QM energy (`E_QM^embedded - E_ces^QM`), used for the
    /// DFT-CES2 outer self-consistency energy convergence criterion.
    pub e_qm_internal_ha: f64,
    /// Time-averaged total MM potential energy reported by LAMMPS (including `fix external`).
    pub e_mm_total_ha: f64,
    /// Time-averaged QM-grid interaction energy injected into LAMMPS (`E_elec + E_ind + E_Pauli`).
    pub e_mm_grid_ha: f64,
    /// Pure MM–MM potential energy (`E_mm_total - E_mm_grid`), eliminating double counting.
    pub e_mm_pure_ha: f64,
    /// Total double-counting-free DFT-CES / DFT-CES2 energy (`E_qm_embedded + E_mm_pure`).
    pub e_ces_total_ha: f64,
}

impl CesEnergyLedger {
    pub fn from_components(
        e_qm_embedded_ha: f64,
        e_ces_qm_ha: f64,
        e_mm_total_ha: f64,
        e_mm_grid_ha: f64,
    ) -> Self {
        let e_qm_internal_ha = e_qm_embedded_ha - e_ces_qm_ha;
        let e_mm_pure_ha = e_mm_total_ha - e_mm_grid_ha;
        let e_ces_total_ha = e_qm_embedded_ha + e_mm_pure_ha;
        Self {
            e_qm_embedded_ha,
            e_ces_qm_ha,
            e_qm_internal_ha,
            e_mm_total_ha,
            e_mm_grid_ha,
            e_mm_pure_ha,
            e_ces_total_ha,
        }
    }

    /// Change in internal QM energy between consecutive outer iterations (Ha).
    pub fn delta_qm_internal_ha(&self, previous: &Self) -> f64 {
        (self.e_qm_internal_ha - previous.e_qm_internal_ha).abs()
    }
}

/// Apply the DFT-CES2 slab dipole correction (`dipc2`) along lattice axis `axis in 0..3` at
/// fractional dipole-sheet plane `position_frac in (0, 1)`.
///
/// Computes the discrete periodic dipole moment relative to plane `p = floor(position_frac * N)`
/// and inserts opposing neutralizing surface charge sheets at planes `p` and `(p + 1) % N`,
/// cancelling the net periodic dipole along `axis` to machine precision while strictly conserving
/// total charge (`sum(delta_rho) == 0`).
pub fn apply_slab_dipole_correction(
    rho_mm: &mut [f64],
    dims: [usize; 3],
    axis: usize,
    position_frac: f64,
) -> Result<f64, EmbeddingError> {
    validate_grid_slice(rho_mm, dims, "rho_mm_dipole_correction")?;
    if axis > 2 {
        return Err(EmbeddingError::InvalidParameter(
            "dipole correction axis must be 0 (x), 1 (y), or 2 (z)",
        ));
    }
    if !position_frac.is_finite() || position_frac <= 0.0 || position_frac >= 1.0 {
        return Err(EmbeddingError::InvalidParameter(
            "dipole correction position_frac must be finite and in (0, 1)",
        ));
    }
    let [nx, ny, nz] = dims;
    let n_axis = dims[axis];
    if n_axis < 2 {
        return Err(EmbeddingError::InvalidParameter(
            "dipole correction requires at least 2 grid points along the slab axis",
        ));
    }
    let pos = ((position_frac * (n_axis as f64)).floor() as usize).min(n_axis - 1);

    // Compute raw discrete dipole moment D = sum rho * s_shifted where s_shifted = m (m < pos)
    // or m - N (m >= pos). Notice s_shifted increments by exactly +1 for every step
    // (pos + k) % N (k = 0..N-1), only jumping across the cut between (pos - 1) and pos.
    //
    // For N >= 4 we insert a Nyquist-free 4-plane box dipole sheet [+c, +c, -c, -c] at
    // (pos, pos+1, pos+2, pos+3) mod N with c = D / (4 * N_perp):
    //   - Total charge change: (+c + c - c - c) * N_perp = 0.
    //   - Dipole change: N_perp * c * ((s0) + (s0+1) - (s0+2) - (s0+3)) = -4 * N_perp * c = -D.
    //   - Nyquist mode (-1)^m: (+1 - 1 - 1 + 1) * (-1)^pos = 0 identically (double zero at
    //     k = N/2), preventing the global (-1)^m checkerboard potential error that a 2-plane
    //     [+1, -1] sheet injects when the FFT Poisson solver zeroes the even-axis Nyquist mode.
    // For degenerate N in {2, 3}, fall back to the 2-plane sheet [+D/N_perp, -D/N_perp].
    let mut dipole = 0.0_f64;
    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                let m = match axis {
                    0 => ix,
                    1 => iy,
                    _ => iz,
                };
                let shifted = if m < pos {
                    m as f64
                } else {
                    (m as f64) - (n_axis as f64)
                };
                dipole += rho_mm[grid_idx(ix, iy, iz, ny, nz)] * shifted;
            }
        }
    }

    let n_perp = ((nx * ny * nz) / n_axis) as f64;
    let stencil: &[(usize, f64)] = if n_axis >= 4 {
        let c = dipole / (4.0 * n_perp);
        &[
            (pos, c),
            ((pos + 1) % n_axis, c),
            ((pos + 2) % n_axis, -c),
            ((pos + 3) % n_axis, -c),
        ]
    } else {
        let c = dipole / n_perp;
        &[(pos, c), ((pos + 1) % n_axis, -c)]
    };

    for &(plane, delta) in stencil {
        match axis {
            0 => {
                for iy in 0..ny {
                    for iz in 0..nz {
                        rho_mm[grid_idx(plane, iy, iz, ny, nz)] += delta;
                    }
                }
            }
            1 => {
                for ix in 0..nx {
                    for iz in 0..nz {
                        rho_mm[grid_idx(ix, plane, iz, ny, nz)] += delta;
                    }
                }
            }
            _ => {
                for ix in 0..nx {
                    for iy in 0..ny {
                        rho_mm[grid_idx(ix, iy, plane, ny, nz)] += delta;
                    }
                }
            }
        }
    }
    Ok(dipole)
}

/// TIP4P rigid-water virtual charge site (M-site) parameters in Hartree atomic units.
///
/// The M-site lies along the H–O–H bisector at distance `om_distance_bohr` from O:
/// `r_M = r_O + (alpha / 2) * ((r_H1 - r_O)_MIC + (r_H2 - r_O)_MIC)`
/// with `alpha = om_distance_bohr / (bond_length_bohr * cos(angle_deg / 2))`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tip4pGeometry {
    pub bond_length_bohr: f64,
    pub angle_deg: f64,
    pub om_distance_bohr: f64,
}

impl Tip4pGeometry {
    pub fn validate(&self) -> Result<(), EmbeddingError> {
        if !self.bond_length_bohr.is_finite() || self.bond_length_bohr <= 0.0 {
            return Err(EmbeddingError::InvalidParameter(
                "tip4p bond_length_bohr must be finite and > 0",
            ));
        }
        if !self.angle_deg.is_finite() || self.angle_deg <= 0.0 || self.angle_deg >= 180.0 {
            return Err(EmbeddingError::InvalidParameter(
                "tip4p angle_deg must be finite and in (0, 180)",
            ));
        }
        if !self.om_distance_bohr.is_finite() || self.om_distance_bohr < 0.0 {
            return Err(EmbeddingError::InvalidParameter(
                "tip4p om_distance_bohr must be finite and >= 0",
            ));
        }
        let alpha = self.alpha();
        if !alpha.is_finite() || alpha < 0.0 || alpha >= 1.0 {
            return Err(EmbeddingError::InvalidParameter(
                "tip4p derived alpha = d_OM / (r_OH * cos(theta/2)) must lie in [0, 1)",
            ));
        }
        Ok(())
    }

    /// Dimensionless M-site bisector weight `alpha = d_OM / (r_OH * cos(theta / 2))`.
    #[inline]
    pub fn alpha(&self) -> f64 {
        let half_rad = 0.5 * self.angle_deg.to_radians();
        self.om_distance_bohr / (self.bond_length_bohr * half_rad.cos())
    }

    /// Compute the periodic minimum-image TIP4P M-site Cartesian position (Bohr) from O, H1, H2.
    pub fn compute_m_site_bohr(
        &self,
        cell: &Cell,
        r_o: [f64; 3],
        r_h1: [f64; 3],
        r_h2: [f64; 3],
    ) -> [f64; 3] {
        let d1 = minimum_image_delta_bohr(cell, r_o, r_h1);
        let d2 = minimum_image_delta_bohr(cell, r_o, r_h2);
        let half_alpha = 0.5 * self.alpha();
        [
            r_o[0] + half_alpha * (d1[0] + d2[0]),
            r_o[1] + half_alpha * (d1[1] + d2[1]),
            r_o[2] + half_alpha * (d1[2] + d2[2]),
        ]
    }

    /// Exact variational chain-rule force redistribution for a TIP4P water molecule:
    /// - `f_m_site`: electrostatic + induction force evaluated at the virtual M-site `r_M`
    /// - `f_o_pauli`: Pauli repulsion force evaluated at the physical oxygen nucleus `r_O`
    ///
    /// Returns `(f_o, f_h1, f_h2)` satisfying exact energy conservation and total momentum
    /// `f_o + f_h1 + f_h2 == f_m_site + f_o_pauli`.
    #[inline]
    pub fn distribute_forces(
        &self,
        f_m_site: [f64; 3],
        f_o_pauli: [f64; 3],
    ) -> ([f64; 3], [f64; 3], [f64; 3]) {
        let alpha = self.alpha();
        let w_o = 1.0 - alpha;
        let w_h = 0.5 * alpha;
        let f_o = std::array::from_fn(|a| f_o_pauli[a] + w_o * f_m_site[a]);
        let f_h = std::array::from_fn(|a| w_h * f_m_site[a]);
        (f_o, f_h, f_h)
    }
}

/// Minimum-image displacement vector `r_to - r_from` in Bohr under arbitrary periodic `Cell`.
#[inline]
pub fn minimum_image_delta_bohr(cell: &Cell, r_from: [f64; 3], r_to: [f64; 3]) -> [f64; 3] {
    let f_from = cell.cartesian_bohr_to_fractional(r_from);
    let f_to = cell.cartesian_bohr_to_fractional(r_to);
    let df = std::array::from_fn(|a| {
        let d = f_to[a] - f_from[a];
        d - d.round()
    });
    cell.fractional_to_cartesian_bohr(df)
}

/// Becke–Johnson damped `C6` dispersion parameters between one `(QM species, MM type)` pair
/// in Hartree atomic units (reproducing DFT-CES2 `PairBjdisp` cleanly without LAMMPS patches).
///
/// Potential: `E(r) = -c6_ha_bohr6 / (r^6 + r0_bohr^6) - shift` for `r < cutoff_bohr`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BjDispersionPair {
    /// Effective dispersion coefficient `C6` in `Ha * Bohr^6` (`>= 0`).
    pub c6_ha_bohr6: f64,
    /// Becke–Johnson damping radius `R0` in `Bohr` (`> 0`).
    pub r0_bohr: f64,
    /// Real-space cutoff radius in `Bohr` (`> 0`).
    pub cutoff_bohr: f64,
    /// Whether to shift the energy to zero at `cutoff_bohr`.
    pub shift_cutoff: bool,
}

impl BjDispersionPair {
    /// DFT-CES2 default BJ damping scale factor (`newb = 2.1` in `pair_bjdisp.cpp`).
    pub const DFT_CES2_BJ_BETA: f64 = 2.1;

    pub fn validate(&self) -> Result<(), EmbeddingError> {
        if !self.c6_ha_bohr6.is_finite() || self.c6_ha_bohr6 < 0.0 {
            return Err(EmbeddingError::InvalidParameter(
                "bj_dispersion c6_ha_bohr6 must be finite and >= 0",
            ));
        }
        if !self.r0_bohr.is_finite() || self.r0_bohr <= 0.0 {
            return Err(EmbeddingError::InvalidParameter(
                "bj_dispersion r0_bohr must be finite and > 0",
            ));
        }
        if !self.cutoff_bohr.is_finite() || self.cutoff_bohr <= 0.0 {
            return Err(EmbeddingError::InvalidParameter(
                "bj_dispersion cutoff_bohr must be finite and > 0",
            ));
        }
        Ok(())
    }

    /// Compute `R0` in **Bohr** from a pair polarizability `alpha_ij` (Bohr^3), matching the
    /// published DFT-CES2 `PairBjdisp` convention (`pair_bjdisp.cpp` in LAMMPS `units real`,
    /// where `R0_ang = beta * ((2/pi)^(1/2) * alpha_ij / 3)^(1/3)` is evaluated in Angstroms
    /// and converted to Bohr via `1 / BOHR_IN_ANGSTROM`).
    pub fn r0_from_polarizability(alpha_ij_bohr3: f64, beta: f64) -> f64 {
        let r0_ang = beta * (((2.0 / PI).sqrt() * alpha_ij_bohr3) / 3.0).cbrt();
        r0_ang / dft_units::BOHR_IN_ANGSTROM
    }
}

/// Return tuple `(energy_ha, qm_forces_ha_bohr, mm_forces_ha_bohr)` of [`evaluate_bj_dispersion_qm_mm`].
pub type BjDispersionOutput = (f64, Vec<[f64; 3]>, Vec<[f64; 3]>);

/// Evaluate periodic QM–MM Becke–Johnson damped `C6` dispersion energy (Ha) and analytic forces
/// `(qm_forces_ha_bohr, mm_forces_ha_bohr)` over all periodic lattice images within `cutoff_bohr`.
///
/// Satisfies exact Newton's third law `sum(F_QM) + sum(F_MM) == 0` and exact energy-gradient
/// consistency for arbitrary orthorhombic or triclinic cells.
pub fn evaluate_bj_dispersion_qm_mm<F>(
    cell: &Cell,
    qm_positions_bohr: &[[f64; 3]],
    mm_positions_bohr: &[[f64; 3]],
    mut pair_lookup: F,
) -> Result<BjDispersionOutput, EmbeddingError>
where
    F: FnMut(usize, usize) -> Option<BjDispersionPair>,
{
    let mut max_cut = 0.0_f64;
    let mut active_pairs = Vec::new();
    for qi in 0..qm_positions_bohr.len() {
        for mi in 0..mm_positions_bohr.len() {
            if let Some(p) = pair_lookup(qi, mi) {
                p.validate()?;
                if p.c6_ha_bohr6 > 0.0 {
                    max_cut = max_cut.max(p.cutoff_bohr);
                    active_pairs.push((qi, mi, p));
                }
            }
        }
    }
    let mut f_qm = vec![[0.0_f64; 3]; qm_positions_bohr.len()];
    let mut f_mm = vec![[0.0_f64; 3]; mm_positions_bohr.len()];
    if active_pairs.is_empty() {
        return Ok((0.0, f_qm, f_mm));
    }

    // Exact periodic image bounds from reciprocal lattice column norms: |s_a| <= |b_a| * r_cut / (2*pi) + 1.
    let b = cell.reciprocal_columns_inverse_bohr();
    let img_max: [i32; 3] = std::array::from_fn(|a| {
        let b_norm = (b[0][a] * b[0][a] + b[1][a] * b[1][a] + b[2][a] * b[2][a]).sqrt();
        ((b_norm * max_cut / TAU).ceil() as i32).max(0)
    });

    let mut shifts = Vec::new();
    for nx in -img_max[0]..=img_max[0] {
        for ny in -img_max[1]..=img_max[1] {
            for nz in -img_max[2]..=img_max[2] {
                shifts.push(cell.fractional_to_cartesian_bohr([nx as f64, ny as f64, nz as f64]));
            }
        }
    }

    let mut energy = 0.0_f64;
    for (qi, mi, p) in active_pairs {
        let d_mic = minimum_image_delta_bohr(cell, mm_positions_bohr[mi], qm_positions_bohr[qi]);
        let cut2 = p.cutoff_bohr * p.cutoff_bohr;
        let r0_6 = p.r0_bohr.powi(6);
        let shift_e = if p.shift_cutoff {
            -p.c6_ha_bohr6 / (p.cutoff_bohr.powi(6) + r0_6)
        } else {
            0.0
        };
        for l in &shifts {
            let dx = d_mic[0] + l[0];
            let dy = d_mic[1] + l[1];
            let dz = d_mic[2] + l[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if r2 >= cut2 {
                continue;
            }
            let r4 = r2 * r2;
            let r6 = r4 * r2;
            let denom = r6 + r0_6;
            energy += (-p.c6_ha_bohr6 / denom) - shift_e;
            // dE/dr_QM = +6 * C6 * r^4 / (r^6 + R0^6)^2 * (r_QM - r_MM)
            // F_QM = -dE/dr_QM = -6 * C6 * r^4 / (r^6 + R0^6)^2 * (r_QM - r_MM)
            let coeff = -6.0 * p.c6_ha_bohr6 * r4 / (denom * denom);
            let fx = coeff * dx;
            let fy = coeff * dy;
            let fz = coeff * dz;
            f_qm[qi][0] += fx;
            f_qm[qi][1] += fy;
            f_qm[qi][2] += fz;
            f_mm[mi][0] -= fx;
            f_mm[mi][1] -= fy;
            f_mm[mi][2] -= fz;
        }
    }

    Ok((energy, f_qm, f_mm))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cubic_cell(a: f64) -> Cell {
        Cell::from_user_rows_bohr([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).unwrap()
    }

    fn triclinic_cell() -> Cell {
        Cell::from_user_rows_bohr([[10.0, 0.0, 0.0], [2.5, 9.5, 0.0], [1.2, 1.8, 11.0]]).unwrap()
    }

    #[test]
    fn cic_deposition_conserves_charge_and_satisfies_exact_trilinear_adjoint() {
        let cell = triclinic_cell();
        let dims = [12, 10, 14];
        let n_total = dims[0] * dims[1] * dims[2];
        let dv = cell.volume_bohr3() / (n_total as f64);

        let positions = vec![
            [0.13, 0.77, 0.42],
            [0.98, 0.01, 0.55],
            [-0.25, 1.33, 2.71],
            [0.50, 0.50, 0.50],
        ];
        let weights = vec![-0.834, 0.417, 0.417, 0.25];
        let rho = deposit_charges_cic(&positions, &weights, dims, &cell, 1).unwrap();

        let total_charge: f64 = rho.iter().sum::<f64>() * dv;
        let expected_charge: f64 = weights.iter().sum();
        assert!((total_charge - expected_charge).abs() < 1e-14);

        // Build an arbitrary smooth periodic scalar field on the grid.
        let mut phi = vec![0.0_f64; n_total];
        for ix in 0..dims[0] {
            let sx = ix as f64 / dims[0] as f64;
            for iy in 0..dims[1] {
                let sy = iy as f64 / dims[1] as f64;
                for iz in 0..dims[2] {
                    let sz = iz as f64 / dims[2] as f64;
                    let idx = grid_idx(ix, iy, iz, dims[1], dims[2]);
                    phi[idx] =
                        (TAU * sx).sin() + 0.5 * (TAU * (sy + sz)).cos() - 0.3 * (TAU * sz).sin();
                }
            }
        }

        // Exact adjoint identity: sum_a w_a * phi(r_a) == dV * sum_g rho_CIC(g) * phi_g
        let mut lhs = 0.0;
        for (pos, &w) in positions.iter().zip(weights.iter()) {
            let (val, _) = sample_grid_trilinear_and_gradient(&phi, dims, &cell, *pos).unwrap();
            lhs += w * val;
        }
        let rhs: f64 = rho.iter().zip(phi.iter()).map(|(r, p)| r * p).sum::<f64>() * dv;
        assert!(
            (lhs - rhs).abs() < 1e-14,
            "adjoint mismatch: lhs={lhs}, rhs={rhs}"
        );
    }

    #[test]
    fn trilinear_gradient_matches_central_finite_difference_on_triclinic_cell() {
        let cell = triclinic_cell();
        let dims = [16, 14, 18];
        let n_total = dims[0] * dims[1] * dims[2];
        let mut field = vec![0.0_f64; n_total];
        for ix in 0..dims[0] {
            let sx = ix as f64 / dims[0] as f64;
            for iy in 0..dims[1] {
                let sy = iy as f64 / dims[1] as f64;
                for iz in 0..dims[2] {
                    let sz = iz as f64 / dims[2] as f64;
                    let idx = grid_idx(ix, iy, iz, dims[1], dims[2]);
                    field[idx] = (TAU * sx).cos() * (TAU * sy).sin() + 0.7 * (TAU * sz).cos();
                }
            }
        }

        // Choose a point strictly inside a voxel so trilinear interpolation is C^infinity locally.
        let r0 = cell.fractional_to_cartesian_bohr([0.333, 0.617, 0.241]);
        let f0 = cell.cartesian_bohr_to_fractional(r0);
        let (_, grad) = sample_grid_trilinear_and_gradient(&field, dims, &cell, f0).unwrap();

        let h = 1.0e-5;
        for alpha in 0..3 {
            let mut rp = r0;
            let mut rm = r0;
            rp[alpha] += h;
            rm[alpha] -= h;
            let (vp, _) = sample_grid_trilinear_and_gradient(
                &field,
                dims,
                &cell,
                cell.cartesian_bohr_to_fractional(rp),
            )
            .unwrap();
            let (vm, _) = sample_grid_trilinear_and_gradient(
                &field,
                dims,
                &cell,
                cell.cartesian_bohr_to_fractional(rm),
            )
            .unwrap();
            let fd = (vp - vm) / (2.0 * h);
            assert!(
                (grad[alpha] - fd).abs() < 1e-10,
                "axis {alpha}: analytic={} fd={fd}",
                grad[alpha]
            );
        }
    }

    #[test]
    fn gaussian_convolution_conserves_integral_and_matches_analytic_mode_decay() {
        let a = 12.0;
        let cell = cubic_cell(a);
        let dims = [16, 16, 16];
        let n_total = dims[0] * dims[1] * dims[2];
        let dv = cell.volume_bohr3() / (n_total as f64);

        let k1 = TAU / a;
        let mut field = vec![0.0_f64; n_total];
        for ix in 0..dims[0] {
            let x = (ix as f64 / dims[0] as f64) * a;
            for iy in 0..dims[1] {
                for iz in 0..dims[2] {
                    field[grid_idx(ix, iy, iz, dims[1], dims[2])] = 2.5 + (k1 * x).cos();
                }
            }
        }
        let sigma = 0.85;
        let blurred = gaussian_convolve_grid(&field, dims, &cell, sigma).unwrap();
        let integral_in: f64 = field.iter().sum::<f64>() * dv;
        let integral_out: f64 = blurred.iter().sum::<f64>() * dv;
        assert!((integral_in - integral_out).abs() < 1e-11 * integral_in.abs());

        let decay = (-0.5 * sigma * sigma * k1 * k1).exp();
        for ix in 0..dims[0] {
            let x = (ix as f64 / dims[0] as f64) * a;
            let expected = 2.5 + decay * (k1 * x).cos();
            let got = blurred[grid_idx(ix, 0, 0, dims[1], dims[2])];
            assert!(
                (got - expected).abs() < 1e-12,
                "got={got} expected={expected}"
            );
        }
    }

    #[test]
    fn electric_field_and_bound_charge_match_analytic_sinusoid() {
        let a = 10.0;
        let cell = cubic_cell(a);
        let dims = [16, 16, 16];
        let n_total = dims[0] * dims[1] * dims[2];
        let k = TAU / a;

        // phi(x) = sin(k x) -> E_x = -k cos(k x), |E|^2 = k^2 cos^2(k x).
        let mut phi = vec![0.0_f64; n_total];
        let mut px = vec![0.0_f64; n_total];
        let zero = vec![0.0_f64; n_total];
        for ix in 0..dims[0] {
            let x = (ix as f64 / dims[0] as f64) * a;
            for iy in 0..dims[1] {
                for iz in 0..dims[2] {
                    let idx = grid_idx(ix, iy, iz, dims[1], dims[2]);
                    phi[idx] = (k * x).sin();
                    px[idx] = (k * x).cos();
                }
            }
        }
        let (efield, esq) = compute_electric_field_and_sq_grids(&phi, dims, &cell).unwrap();
        let rho_bound =
            bound_charge_from_polarization(&[px, zero.clone(), zero], dims, &cell).unwrap();
        let net_bound: f64 = rho_bound.iter().sum();
        assert!(net_bound.abs() < 1e-12);

        let efield_fd = compute_electric_field_fd_grids(&phi, dims, &cell).unwrap();
        let h = a / (dims[0] as f64);
        let fd_scale = (k * h).sin() / (k * h);
        for ix in 0..dims[0] {
            let x = (ix as f64 / dims[0] as f64) * a;
            let idx = grid_idx(ix, 0, 0, dims[1], dims[2]);
            let ex_exp = -k * (k * x).cos();
            assert!((efield[0][idx] - ex_exp).abs() < 1e-12);
            assert!((esq[idx] - ex_exp * ex_exp).abs() < 1e-12);
            assert!((efield_fd[0][idx] - fd_scale * ex_exp).abs() < 1e-12);
            // Central FD of P_x = cos(k x) gives -(cos(k(x+h)) - cos(k(x-h)))/(2h)
            // = k * (sin(kh)/(kh)) * sin(kx).
            let rb_exp = k * fd_scale * (k * x).sin();
            assert!((rho_bound[idx] - rb_exp).abs() < 1e-12);
        }
    }

    #[test]
    fn bound_charge_central_fd_has_strict_compact_support_and_exact_dipole_conservation() {
        struct DipoleCase {
            label: &'static str,
            cell: Cell,
            dims: [usize; 3],
            pos_frac: [f64; 3],
            far_ijk: [usize; 3],
        }
        let cases = [
            DipoleCase {
                label: "cubic_interior",
                cell: cubic_cell(12.0),
                dims: [24, 24, 24],
                pos_frac: [0.5, 0.5, 0.5],
                far_ijk: [2, 2, 2],
            },
            DipoleCase {
                label: "cubic_boundary_origin",
                cell: cubic_cell(12.0),
                dims: [24, 24, 24],
                pos_frac: [0.0, 0.0, 0.0],
                far_ijk: [12, 12, 12],
            },
            DipoleCase {
                label: "cubic_boundary_straddle",
                cell: cubic_cell(12.0),
                dims: [24, 24, 24],
                pos_frac: [0.99, 0.01, 0.5],
                far_ijk: [12, 12, 12],
            },
            DipoleCase {
                label: "triclinic_interior",
                cell: triclinic_cell(),
                dims: [20, 20, 20],
                pos_frac: [0.43, 0.57, 0.31],
                far_ijk: [0, 0, 0],
            },
            DipoleCase {
                label: "triclinic_boundary_straddle",
                cell: triclinic_cell(),
                dims: [20, 20, 20],
                pos_frac: [0.98, 0.02, 0.99],
                far_ijk: [10, 10, 10],
            },
        ];
        let dipole = [0.37_f64, -0.52, 0.81];

        for case in &cases {
            let label = case.label;
            let cell = &case.cell;
            let dims = case.dims;
            let pos_frac = case.pos_frac;
            let far_ijk = case.far_ijk;
            let n_total = dims[0] * dims[1] * dims[2];
            let dv = cell.volume_bohr3() / (n_total as f64);

            let pol: [Vec<f64>; 3] = std::array::from_fn(|a| {
                deposit_charges_cic(&[pos_frac], &[dipole[a]], dims, cell, 1).unwrap()
            });
            let rho_bound = bound_charge_from_polarization(&pol, dims, cell).unwrap();

            // 1. Exact global charge neutrality.
            let net_q: f64 = rho_bound.iter().sum::<f64>() * dv;
            assert!(
                net_q.abs() < 1e-13,
                "{label}: net bound charge not zero: {net_q}"
            );

            // 2. Strict compact support: identically zero away from the CIC dipole.
            let far_idx = grid_idx(far_ijk[0], far_ijk[1], far_ijk[2], dims[1], dims[2]);
            assert_eq!(
                rho_bound[far_idx], 0.0,
                "{label}: bound charge must be identically zero away from CIC dipole"
            );

            // 3. Exact local dipole conservation in continuous minimum-image unwrapped
            //    coordinates relative to the dipole center `pos_frac` (works across periodic
            //    boundaries and on non-orthogonal triclinic cells).
            let mut meas = [0.0_f64; 3];
            for ix in 0..dims[0] {
                for iy in 0..dims[1] {
                    for iz in 0..dims[2] {
                        let df = [
                            (ix as f64 / dims[0] as f64 - pos_frac[0] + 0.5).rem_euclid(1.0) - 0.5,
                            (iy as f64 / dims[1] as f64 - pos_frac[1] + 0.5).rem_euclid(1.0) - 0.5,
                            (iz as f64 / dims[2] as f64 - pos_frac[2] + 0.5).rem_euclid(1.0) - 0.5,
                        ];
                        let dr = cell.fractional_to_cartesian_bohr(df);
                        let q = rho_bound[grid_idx(ix, iy, iz, dims[1], dims[2])] * dv;
                        for a in 0..3 {
                            meas[a] += dr[a] * q;
                        }
                    }
                }
            }
            for a in 0..3 {
                assert!(
                    (meas[a] - dipole[a]).abs() < 1e-12,
                    "{label} dipole axis {a}: measured={} expected={}",
                    meas[a],
                    dipole[a]
                );
            }
        }
    }

    #[test]
    fn induction_central_fd_field_and_bound_charge_are_exact_discrete_adjoints_on_triclinic_cell() {
        let cell = triclinic_cell();
        let dims = [16, 18, 20];
        let n_total = dims[0] * dims[1] * dims[2];
        let dv = cell.volume_bohr3() / (n_total as f64);

        // Smooth multi-harmonic periodic potential phi(r) with all 3 axes coupled.
        let mut phi = vec![0.0_f64; n_total];
        for ix in 0..dims[0] {
            let fx = ix as f64 / dims[0] as f64;
            for iy in 0..dims[1] {
                let fy = iy as f64 / dims[1] as f64;
                for iz in 0..dims[2] {
                    let fz = iz as f64 / dims[2] as f64;
                    phi[grid_idx(ix, iy, iz, dims[1], dims[2])] = (TAU * fx + 0.3).sin()
                        + 0.6 * (TAU * (fy - 2.0 * fz)).cos()
                        + 0.4 * (TAU * (2.0 * fx + fy + fz)).sin();
                }
            }
        }

        let e_fd = compute_electric_field_fd_grids(&phi, dims, &cell).unwrap();
        let alpha = 5.20_f64;

        // Test both an interior off-grid atom and a boundary-straddling atom.
        for frac in [[0.37, 0.61, 0.29], [0.99, 0.02, 0.97]] {
            let mut e_at = [0.0_f64; 3];
            let mut grad_e = [[0.0_f64; 3]; 3];
            for a in 0..3 {
                let (v, g) =
                    sample_grid_trilinear_and_gradient(&e_fd[a], dims, &cell, frac).unwrap();
                e_at[a] = v;
                grad_e[a] = g;
            }
            let u_mm = -0.5 * alpha * (e_at[0] * e_at[0] + e_at[1] * e_at[1] + e_at[2] * e_at[2]);

            // Deposit P_eff = 0.5 * alpha * E_FD_tri via CIC and evaluate QM induction energy
            // U_qm = int phi * (-div_FD P_eff) dV.
            let pol: [Vec<f64>; 3] = std::array::from_fn(|a| {
                deposit_charges_cic(&[frac], &[0.5 * alpha * e_at[a]], dims, &cell, 1).unwrap()
            });
            let rho_bound = bound_charge_from_polarization(&pol, dims, &cell).unwrap();
            let u_qm: f64 = phi
                .iter()
                .zip(rho_bound.iter())
                .map(|(&p, &rb)| p * rb)
                .sum::<f64>()
                * dv;

            assert!(
                (u_qm - u_mm).abs() < 1e-13,
                "frac={frac:?}: discrete adjoint mismatch U_qm={u_qm:.16e} vs U_mm={u_mm:.16e}"
            );

            // Verify analytic chain-rule MM force F_k = +alpha * sum_a E_a * dE_a/dr_k against
            // central finite differences of U_mm(r).
            let r0 = cell.fractional_to_cartesian_bohr(frac);
            let h = 1.0e-5;
            for k in 0..3 {
                let f_analytic = alpha
                    * (e_at[0] * grad_e[0][k] + e_at[1] * grad_e[1][k] + e_at[2] * grad_e[2][k]);
                let mut rp = r0;
                let mut rm = r0;
                rp[k] += h;
                rm[k] -= h;
                let eval_u = |r: [f64; 3]| -> f64 {
                    let f = cell.cartesian_bohr_to_fractional(r);
                    let mut esq = 0.0;
                    for grid in &e_fd {
                        let (v, _) =
                            sample_grid_trilinear_and_gradient(grid, dims, &cell, f).unwrap();
                        esq += v * v;
                    }
                    -0.5 * alpha * esq
                };
                let f_fd = -(eval_u(rp) - eval_u(rm)) / (2.0 * h);
                assert!(
                    (f_analytic - f_fd).abs() < 1e-9,
                    "frac={frac:?} axis {k}: F_analytic={f_analytic} vs F_fd={f_fd}"
                );
            }
        }
    }

    #[test]
    fn slab_dipole_correction_eliminates_nyquist_mode_and_checkerboard_potential_ripple() {
        // Reproduce a dipolar water layer in a slab box and verify that the 4-plane dipole
        // sheet injects zero Nyquist mode so the FFT Poisson potential has no (-1)^iz ripple.
        let dims = [4, 4, 64];
        let n_total = dims[0] * dims[1] * dims[2];
        let cell =
            Cell::from_matrix_columns_bohr([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 40.0]])
                .unwrap();
        let dv = cell.volume_bohr3() / (n_total as f64);
        let mut rho = vec![0.0_f64; n_total];
        // Place a neutral dipolar layer centered at iz=24..27 (away from slab plane iz=10)
        for ix in 0..dims[0] {
            for iy in 0..dims[1] {
                let norm = (dims[0] * dims[1]) as f64 * dv;
                rho[grid_idx(ix, iy, 24, dims[1], dims[2])] += 0.5 / norm;
                rho[grid_idx(ix, iy, 25, dims[1], dims[2])] += 0.5 / norm;
                rho[grid_idx(ix, iy, 26, dims[1], dims[2])] -= 0.5 / norm;
                rho[grid_idx(ix, iy, 27, dims[1], dims[2])] -= 0.5 / norm;
            }
        }
        let nyq_before: f64 = (0..dims[2])
            .map(|iz| {
                let s = if iz % 2 == 0 { 1.0 } else { -1.0 };
                s * rho[grid_idx(0, 0, iz, dims[1], dims[2])]
            })
            .sum();
        assert!(nyq_before.abs() < 1e-12);

        apply_slab_dipole_correction(&mut rho, dims, 2, 0.88).unwrap();

        // Nyquist mode must remain identically zero after inserting the 4-plane dipole sheet.
        let nyq_after: f64 = (0..dims[2])
            .map(|iz| {
                let s = if iz % 2 == 0 { 1.0 } else { -1.0 };
                s * rho[grid_idx(0, 0, iz, dims[1], dims[2])]
            })
            .sum();
        assert!(
            nyq_after.abs() < 1e-12,
            "dipole sheet injected nonzero Nyquist mode: {nyq_after}"
        );

        // Solve periodic FFT Poisson with Nyquist zeroed (identical to embedding.rs) and verify
        // that phi(z) at the QM slab plane iz=10 has negligible even-odd checkerboard ripple.
        let mut plan = FftPlan3d::new(dims).unwrap();
        let rho_c =
            Array3::from_shape_vec(dims, rho.iter().map(|&v| Complex64::new(v, 0.0)).collect())
                .unwrap();
        let mut rho_g = Array3::<Complex64>::zeros(dims);
        plan.to_reciprocal(&rho_c, &mut rho_g).unwrap();
        let b = cell.reciprocal_columns_inverse_bohr();
        let mut phi_g = Array3::<Complex64>::zeros(dims);
        let rg = rho_g.as_slice().unwrap();
        let pg = phi_g.as_slice_mut().unwrap();
        for flat_idx in 1..n_total {
            if is_even_nyquist(dims, flat_idx) {
                continue;
            }
            let g = skew_adjoint_g_cart(dims, flat_idx, b);
            let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
            if g2 > 0.0 {
                pg[flat_idx] = rg[flat_idx] * (4.0 * PI / g2);
            }
        }
        let mut phi_r = Array3::<Complex64>::zeros(dims);
        plan.to_real(&phi_g, &mut phi_r).unwrap();
        let p9 = phi_r[[0, 0, 9]].re;
        let p10 = phi_r[[0, 0, 10]].re;
        let p11 = phi_r[[0, 0, 11]].re;
        let ripple = (p10 - 0.5 * (p9 + p11)).abs();
        assert!(
            ripple < 1e-6,
            "even-odd checkerboard ripple at slab plane too large: {ripple:.3e} Ha/e"
        );
    }

    #[test]
    fn ces2_pauli_radius_potential_and_energy_ledger_are_consistent() {
        let o = PauliSpeciesParams::published_ces2_defaults("O").unwrap();
        let h = PauliSpeciesParams::published_ces2_defaults("H").unwrap();
        assert!((o.pauli_radius_bohr() - (((2.0 / PI).sqrt() * 5.20) / 3.0).cbrt()).abs() < 1e-15);
        assert!(h.pauli_radius_bohr() > 0.0 && o.pauli_radius_bohr() > h.pauli_radius_bohr());

        let cell = cubic_cell(10.0);
        let dims = [8, 8, 8];
        let n_o = deposit_charges_cic(&[[0.5, 0.5, 0.5]], &[1.0], dims, &cell, 1).unwrap();
        let v_pauli = build_ces2_mm_pauli_potential(&[(&o, &n_o)], dims, &cell).unwrap();
        let dv = cell.volume_bohr3() / (dims[0] * dims[1] * dims[2]) as f64;
        // Integral of V_Pauli(r) over the cell equals a_O * (number of O atoms = 1).
        let int_v: f64 = v_pauli.iter().sum::<f64>() * dv;
        assert!((int_v - o.repulsion_a_ha_bohr3).abs() < 1e-12);

        let l0 = CesEnergyLedger::from_components(-17.20, -0.05, -0.30, -0.05);
        let l1 = CesEnergyLedger::from_components(-17.22, -0.06, -0.31, -0.06);
        assert!((l0.e_qm_internal_ha - (-17.15)).abs() < 1e-14);
        assert!((l0.e_mm_pure_ha - (-0.25)).abs() < 1e-14);
        assert!((l0.e_ces_total_ha - (-17.45)).abs() < 1e-14);
        assert!((l1.delta_qm_internal_ha(&l0) - 0.01).abs() < 1e-14);
    }

    #[test]
    fn slab_dipole_correction_cancels_periodic_dipole_and_conserves_charge_all_axes() {
        let dims = [8, 10, 12];
        let n_total = dims[0] * dims[1] * dims[2];
        let mut base = vec![0.0_f64; n_total];
        for ix in 0..dims[0] {
            for iy in 0..dims[1] {
                for iz in 0..dims[2] {
                    let idx = grid_idx(ix, iy, iz, dims[1], dims[2]);
                    // Asymmetric dipole-bearing charge distribution
                    base[idx] = ((ix as f64) - 2.3) * 0.02 + ((iy as f64) - 4.1) * 0.015
                        - ((iz as f64) - 5.2) * 0.03;
                }
            }
        }
        let orig_sum: f64 = base.iter().sum();

        for axis in 0..3 {
            let mut rho = base.clone();
            let raw_dip = apply_slab_dipole_correction(&mut rho, dims, axis, 0.80).unwrap();
            assert!(
                raw_dip.abs() > 1e-3,
                "test fixture must carry nonzero dipole"
            );
            let new_sum: f64 = rho.iter().sum();
            assert!(
                (new_sum - orig_sum).abs() < 1e-12,
                "axis {axis}: charge not conserved ({new_sum} vs {orig_sum})"
            );
            // Applying a second time MUST report identically zero remaining dipole!
            let residual_dip = apply_slab_dipole_correction(&mut rho, dims, axis, 0.80).unwrap();
            assert!(
                residual_dip.abs() < 1e-12,
                "axis {axis}: residual dipole not zero: {residual_dip}"
            );
        }
    }

    #[test]
    fn tip4p_m_site_and_chain_rule_forces_match_central_finite_differences() {
        let cell = cubic_cell(12.0);
        // TIP4P/2005 parameters converted to Bohr (r_OH = 0.9572 A, theta = 104.52 deg, d_OM = 0.1546 A)
        let b2a = 0.529_177_210_903;
        let tip4p = Tip4pGeometry {
            bond_length_bohr: 0.9572 / b2a,
            angle_deg: 104.52,
            om_distance_bohr: 0.1546 / b2a,
        };
        tip4p.validate().unwrap();

        // Place O near box boundary so H1 wraps across periodic boundary!
        let r_o = [11.8, 4.0, 5.0];
        let r_h1 = [0.6, 5.1, 5.2]; // wrapped across x = 12 Bohr
        let r_h2 = [11.4, 2.7, 5.3];

        // Smooth periodic test potentials U_M(r) and U_Pauli(r)
        let k = TAU / 12.0;
        let eval_u_and_f = |r: [f64; 3], phase: f64| -> (f64, [f64; 3]) {
            let u = (k * r[0] + phase).sin()
                + 0.7 * (k * r[1] - 0.3).cos()
                + 0.4 * (k * r[2] + 0.5).sin();
            let f = [
                -k * (k * r[0] + phase).cos(),
                0.7 * k * (k * r[1] - 0.3).sin(),
                -0.4 * k * (k * r[2] + 0.5).cos(),
            ];
            (u, f)
        };

        let r_m = tip4p.compute_m_site_bohr(&cell, r_o, r_h1, r_h2);
        let (_, f_m) = eval_u_and_f(r_m, 0.2);
        let (_, f_p) = eval_u_and_f(r_o, 1.1);
        let (f_o, f_h1, f_h2) = tip4p.distribute_forces(f_m, f_p);

        // Total force conservation
        for a in 0..3 {
            assert!(((f_o[a] + f_h1[a] + f_h2[a]) - (f_m[a] + f_p[a])).abs() < 1e-14);
        }

        // Verify all 9 Cartesian force components against central finite differences!
        let total_energy = |ro: [f64; 3], rh1: [f64; 3], rh2: [f64; 3]| -> f64 {
            let rm = tip4p.compute_m_site_bohr(&cell, ro, rh1, rh2);
            eval_u_and_f(rm, 0.2).0 + eval_u_and_f(ro, 1.1).0
        };
        let h = 1.0e-5;
        let analytic = [f_o, f_h1, f_h2];
        for atom in 0..3 {
            for axis in 0..3 {
                let mut coords = [r_o, r_h1, r_h2];
                coords[atom][axis] += h;
                let ep = total_energy(coords[0], coords[1], coords[2]);
                coords[atom][axis] -= 2.0 * h;
                let em = total_energy(coords[0], coords[1], coords[2]);
                let fd = -(ep - em) / (2.0 * h);
                assert!(
                    (analytic[atom][axis] - fd).abs() < 1e-10,
                    "atom {atom} axis {axis}: analytic={} fd={fd}",
                    analytic[atom][axis]
                );
            }
        }
    }

    #[test]
    fn bj_r0_from_polarizability_matches_published_graphene_water_bohr_values() {
        // From dft-ces/dft-ces2 example/base.in.lammps (C-O: alpha_ij=6.51134594, C-H: 3.88918809;
        // upstream pair_bjdisp.cpp uses 3.141592 for pi, matching to ~7e-5 Bohr).
        let r0_co = BjDispersionPair::r0_from_polarizability(
            6.511_345_94,
            BjDispersionPair::DFT_CES2_BJ_BETA,
        );
        let r0_ch = BjDispersionPair::r0_from_polarizability(
            3.889_188_09,
            BjDispersionPair::DFT_CES2_BJ_BETA,
        );
        assert!(
            (r0_co - 4.765_568_2).abs() < 1e-6,
            "C-O R0 mismatch: {r0_co}"
        );
        assert!(
            (r0_ch - 4.013_384_3).abs() < 1e-6,
            "C-H R0 mismatch: {r0_ch}"
        );
    }

    #[test]
    fn bj_dispersion_matches_central_fd_and_newtons_third_law_on_triclinic_cell() {
        let cell = triclinic_cell();
        let qm = vec![[1.2, 2.3, 3.1], [4.5, 1.9, 6.2]];
        let mm = vec![[2.8, 3.7, 4.9], [7.1, 6.4, 2.0], [0.5, 8.2, 9.1]];
        let pair = BjDispersionPair {
            c6_ha_bohr6: 42.5,
            r0_bohr: 4.2,
            cutoff_bohr: 14.0,
            shift_cutoff: true,
        };

        let (_, f_qm, f_mm) =
            evaluate_bj_dispersion_qm_mm(&cell, &qm, &mm, |_, _| Some(pair)).unwrap();

        // Exact Newton's third law
        for axis in 0..3 {
            let sum_qm: f64 = f_qm.iter().map(|f| f[axis]).sum();
            let sum_mm: f64 = f_mm.iter().map(|f| f[axis]).sum();
            assert!((sum_qm + sum_mm).abs() < 1e-14);
        }

        let h = 1.0e-5;
        for qi in 0..qm.len() {
            for axis in 0..3 {
                let mut qp = qm.clone();
                let mut qm_m = qm.clone();
                qp[qi][axis] += h;
                qm_m[qi][axis] -= h;
                let (ep, _, _) =
                    evaluate_bj_dispersion_qm_mm(&cell, &qp, &mm, |_, _| Some(pair)).unwrap();
                let (em, _, _) =
                    evaluate_bj_dispersion_qm_mm(&cell, &qm_m, &mm, |_, _| Some(pair)).unwrap();
                let fd = -(ep - em) / (2.0 * h);
                assert!(
                    (f_qm[qi][axis] - fd).abs() < 1e-10,
                    "QM[{qi}][{axis}]: analytic={} fd={fd}",
                    f_qm[qi][axis]
                );
            }
        }
        for mi in 0..mm.len() {
            for axis in 0..3 {
                let mut mp = mm.clone();
                let mut mm_m = mm.clone();
                mp[mi][axis] += h;
                mm_m[mi][axis] -= h;
                let (ep, _, _) =
                    evaluate_bj_dispersion_qm_mm(&cell, &qm, &mp, |_, _| Some(pair)).unwrap();
                let (em, _, _) =
                    evaluate_bj_dispersion_qm_mm(&cell, &qm, &mm_m, |_, _| Some(pair)).unwrap();
                let fd = -(ep - em) / (2.0 * h);
                assert!(
                    (f_mm[mi][axis] - fd).abs() < 1e-10,
                    "MM[{mi}][{axis}]: analytic={} fd={fd}",
                    f_mm[mi][axis]
                );
            }
        }
    }

    #[test]
    fn ces_scalar_grid_rejects_every_metadata_mismatch_fail_closed() {
        let cell = triclinic_cell();
        let dims = [4, 5, 6];
        let n = dims[0] * dims[1] * dims[2];
        let vals: Vec<f64> = (0..n).map(|i| (i as f64) * 1.0e-3).collect();

        let valid_phi = CesScalarGrid::new_for_cell(
            "phi_qm",
            CesGridUnit::HartreePerE,
            &cell,
            dims,
            vals.clone(),
        )
        .unwrap();
        let valid_n = CesScalarGrid::new_for_cell(
            "n_qm",
            CesGridUnit::ElectronsPerBohr3,
            &cell,
            dims,
            vals.clone(),
        )
        .unwrap();
        let qm_ok = QmGridExchange {
            phi_qm: valid_phi.clone(),
            n_qm: valid_n.clone(),
        };
        qm_ok.validate(&cell, dims).unwrap();

        let valid_rho = CesScalarGrid::new_for_cell(
            "rho_mm",
            CesGridUnit::ChargePerBohr3,
            &cell,
            dims,
            vals.clone(),
        )
        .unwrap();
        let valid_pauli =
            CesScalarGrid::new_for_cell("v_pauli", CesGridUnit::Hartree, &cell, dims, vals.clone())
                .unwrap();
        let mm_ok = MmGridExchange {
            rho_mm: valid_rho.clone(),
            v_pauli: Some(valid_pauli.clone()),
        };
        let ces_in = mm_ok.to_ces_grid_input(&cell, dims).unwrap();
        assert_eq!(ces_in.dims, dims);
        assert_eq!(ces_in.rho_mm_e_per_bohr3, vals);
        assert_eq!(ces_in.v_pauli_ha.as_deref(), Some(vals.as_slice()));

        // 1. Unit mismatch must fail closed (never silently rescale).
        let mut wrong_unit = valid_phi.clone();
        wrong_unit.meta.unit = CesGridUnit::Hartree;
        assert!(matches!(
            QmGridExchange {
                phi_qm: wrong_unit,
                n_qm: valid_n.clone(),
            }
            .validate(&cell, dims),
            Err(EmbeddingError::GridUnitMismatch {
                field: "phi_qm",
                expected: "Ha/e",
                actual: "Ha",
            })
        ));

        // 2. Axis order mismatch must fail closed (never silently transpose).
        let mut wrong_axis = valid_rho.clone();
        wrong_axis.meta.axis_order = CesGridAxisOrder::XFastest;
        assert!(matches!(
            MmGridExchange {
                rho_mm: wrong_axis,
                v_pauli: None,
            }
            .to_ces_grid_input(&cell, dims),
            Err(EmbeddingError::GridAxisOrderMismatch {
                field: "rho_mm",
                expected: "C_z_fastest",
                actual: "Fortran_x_fastest",
            })
        ));

        // 3. Nonzero / mismatched origin must fail closed (never silently shift).
        let mut wrong_origin = valid_rho.clone();
        wrong_origin.meta.origin_bohr = [1.0e-6, 0.0, 0.0];
        assert!(matches!(
            MmGridExchange {
                rho_mm: wrong_origin,
                v_pauli: None,
            }
            .validate(&cell, dims),
            Err(EmbeddingError::GridOriginMismatch {
                field: "rho_mm",
                ..
            })
        ));

        // 4. Cell mismatch must fail closed (never silently stretch/ignore).
        let mut wrong_cell = valid_pauli.clone();
        wrong_cell.meta.cell_columns_bohr[0][0] += 1.0e-6;
        assert!(matches!(
            MmGridExchange {
                rho_mm: valid_rho.clone(),
                v_pauli: Some(wrong_cell),
            }
            .validate(&cell, dims),
            Err(EmbeddingError::GridCellMismatch {
                field: "v_pauli",
                ..
            })
        ));

        // 5. Grid dims mismatch must fail closed.
        assert!(matches!(
            qm_ok.validate(&cell, [4, 5, 7]),
            Err(EmbeddingError::GridDimensionMismatch {
                expected: [4, 5, 7],
                actual: [4, 5, 6],
            })
        ));

        // 6. Buffer length mismatch must fail closed.
        let mut wrong_len = valid_n.clone();
        wrong_len.values.pop();
        assert!(matches!(
            QmGridExchange {
                phi_qm: valid_phi.clone(),
                n_qm: wrong_len,
            }
            .validate(&cell, dims),
            Err(EmbeddingError::GridLengthMismatch {
                field: "n_qm",
                expected: 120,
                actual: 119,
            })
        ));

        // 7. Nonfinite value must fail closed.
        let mut nonfinite = valid_rho.clone();
        nonfinite.values[0] = f64::NAN;
        assert!(matches!(
            MmGridExchange {
                rho_mm: nonfinite,
                v_pauli: None,
            }
            .validate(&cell, dims),
            Err(EmbeddingError::NonFinite("rho_mm"))
        ));
    }
}
