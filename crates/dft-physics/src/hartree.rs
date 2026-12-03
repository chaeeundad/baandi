//! Full-grid Coulomb kernel, with the G=0 coefficient explicitly zero.
use crate::{PhysicsError, xc::checked_density};
use dft_geometry::Cell;
use dft_numerics::Fft3d;
use dft_units::Hartree;
use ndarray::Array3;
use num_complex::Complex64;
use std::f64::consts::PI;

pub struct HartreeGrid {
    /// Ha; complex to preserve the canonical Nyquist convention on skew cells.
    pub potential: Array3<Complex64>,
    pub reciprocal_potential: Array3<Complex64>,
    pub energy: Hartree,
}

/// Squared reciprocal lengths in Bohr^-2, including negative even Nyquist.
pub fn squared_frequencies(cell: &Cell, dims: [usize; 3]) -> Result<Array3<f64>, PhysicsError> {
    if dims.contains(&0) {
        return Err(PhysicsError::Shape);
    }
    let count = dims
        .iter()
        .try_fold(1_usize, |count, &n| count.checked_mul(n))
        .ok_or(PhysicsError::Unrepresentable)?;
    if count > isize::MAX as usize / std::mem::size_of::<f64>() {
        return Err(PhysicsError::Unrepresentable);
    }
    let b = cell.reciprocal_columns_inverse_bohr();
    let values = Array3::from_shape_fn(dims, |(i, j, k)| {
        let indices = [i, j, k];
        let m: [f64; 3] = std::array::from_fn(|a| {
            if indices[a] <= (dims[a] - 1) / 2 {
                indices[a] as f64
            } else {
                indices[a] as f64 - dims[a] as f64
            }
        });
        (0..3)
            .map(|a| (0..3).map(|j| b[a][j] * m[j]).sum::<f64>().powi(2))
            .sum::<f64>()
    });
    if values.iter().any(|g| !g.is_finite()) {
        return Err(PhysicsError::Unrepresentable);
    }
    Ok(values)
}

/// Frequencies outside the density sphere are the caller's responsibility.
/// No radial filtering or Nyquist symmetrization is applied.
pub fn evaluate(
    n: &Array3<f64>,
    cell: &Cell,
    fft: &mut impl Fft3d,
) -> Result<HartreeGrid, PhysicsError> {
    let g2 = squared_frequencies(cell, fft.shape())?;
    evaluate_inner(n, &g2, cell.volume_bohr3(), fft, None, false, false)
}

/// Full-grid Hartree evaluation with compensated energy accumulation.
///
/// Used by PW+AO energy audits on large grids: sequential positive-term
/// accumulation can lose the reciprocal tail and violate 2 E_H = integral n V_H.
/// The potential and FFT arithmetic are unchanged. The existing `evaluate`
/// entry point retains its arithmetic for the frozen oracle.
pub fn evaluate_compensated(
    n: &Array3<f64>,
    cell: &Cell,
    fft: &mut impl Fft3d,
) -> Result<HartreeGrid, PhysicsError> {
    let g2 = squared_frequencies(cell, fft.shape())?;
    evaluate_inner(n, &g2, cell.volume_bohr3(), fft, None, true, false)
}

/// Full-grid Hartree evaluation with compensated energy accumulation for signed
/// real densities (e.g. Broyden-mixed vacuum densities with tiny negative ripples
/// when `xc_screen_negative` is active). Rejects non-finite values.
pub fn evaluate_signed_compensated(
    n: &Array3<f64>,
    cell: &Cell,
    fft: &mut impl Fft3d,
) -> Result<HartreeGrid, PhysicsError> {
    let g2 = squared_frequencies(cell, fft.shape())?;
    evaluate_inner(n, &g2, cell.volume_bohr3(), fft, None, true, true)
}

/// As [`evaluate_signed_compensated`], reusing a precomputed `squared_frequencies` grid
/// across fixed-cell SCF iterations.
pub fn evaluate_signed_compensated_with_g2(
    n: &Array3<f64>,
    g2: &Array3<f64>,
    volume_bohr3: f64,
    fft: &mut impl Fft3d,
) -> Result<HartreeGrid, PhysicsError> {
    if g2.shape() != fft.shape() {
        return Err(PhysicsError::Shape);
    }
    evaluate_inner(n, g2, volume_bohr3, fft, None, true, true)
}

/// As `evaluate`, and copies the Fourier coefficients of the checked density
/// (`to_reciprocal` normalization, before the Coulomb kernel) into `keep`,
/// which must have the grid shape. The potential and energy are bit-identical
/// to `evaluate` (ticket MPI-REMAINING: the standard stop-rule estimate reuses
/// these coefficients instead of transforming the residual again).
pub fn evaluate_keeping_density(
    n: &Array3<f64>,
    cell: &Cell,
    fft: &mut impl Fft3d,
    keep: &mut Array3<Complex64>,
) -> Result<HartreeGrid, PhysicsError> {
    if keep.shape() != n.shape() {
        return Err(PhysicsError::Shape);
    }
    let g2 = squared_frequencies(cell, fft.shape())?;
    evaluate_inner(n, &g2, cell.volume_bohr3(), fft, Some(keep), false, false)
}

fn evaluate_inner(
    n: &Array3<f64>,
    g2: &Array3<f64>,
    volume_bohr3: f64,
    fft: &mut impl Fft3d,
    keep: Option<&mut Array3<Complex64>>,
    compensated: bool,
    allow_signed: bool,
) -> Result<HartreeGrid, PhysicsError> {
    if n.shape() != fft.shape() {
        return Err(PhysicsError::Shape);
    }
    let mut real = Array3::zeros(n.raw_dim());
    if allow_signed {
        for (z, &val) in real.iter_mut().zip(n) {
            if !val.is_finite() {
                return Err(PhysicsError::Density(val));
            }
            *z = Complex64::new(val, 0.0);
        }
    } else {
        for (z, &n) in real.iter_mut().zip(n) {
            *z = Complex64::new(checked_density(n)?, 0.0);
        }
    }
    let mut reciprocal = Array3::zeros(n.raw_dim());
    fft.to_reciprocal(&real, &mut reciprocal)?;
    if let Some(keep) = keep {
        keep.assign(&reciprocal);
    }
    let mut energy = 0.0_f64;
    let mut correction = 0.0_f64;
    for ((index, z), &g2) in reciprocal.indexed_iter_mut().zip(g2) {
        if index == (0, 0, 0) {
            *z = Complex64::default();
        } else {
            let kernel = 4.0 * PI / g2;
            let term = kernel * z.norm_sqr();
            if compensated {
                let next = energy + term;
                correction += if energy.abs() >= term.abs() {
                    (energy - next) + term
                } else {
                    (term - next) + energy
                };
                energy = next;
            } else {
                energy += term;
            }
            *z *= kernel;
        }
    }
    if compensated {
        energy += correction;
    }
    energy *= 0.5 * volume_bohr3;
    fft.to_real(&reciprocal, &mut real)?;
    if !energy.is_finite() || real.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
        return Err(PhysicsError::Unrepresentable);
    }
    Ok(HartreeGrid {
        potential: real,
        reciprocal_potential: reciprocal,
        energy: Hartree(energy),
    })
}

/// Energy-only full-grid Coulomb evaluation and checked-density Fourier coefficients.
/// Keeps the full evaluator's frequency arithmetic and accumulation order, but
/// does not construct a potential or perform an inverse transform. The returned
/// coefficients use `checked_density` (including its roundoff-negative clamp).
pub fn energy_and_density_reciprocal(
    n: &Array3<f64>,
    cell: &Cell,
    fft: &mut impl Fft3d,
) -> Result<(Hartree, Array3<Complex64>), PhysicsError> {
    let dims = fft.shape();
    if n.shape() != dims || dims.contains(&0) {
        return Err(PhysicsError::Shape);
    }
    let mut real = Array3::zeros(n.raw_dim());
    for (z, &n) in real.iter_mut().zip(n) {
        *z = Complex64::new(checked_density(n)?, 0.0);
    }
    let mut reciprocal = Array3::zeros(n.raw_dim());
    fft.to_reciprocal(&real, &mut reciprocal)?;
    let b = cell.reciprocal_columns_inverse_bohr();
    let mut energy = 0.0;
    for ((i, j, k), z) in reciprocal.indexed_iter() {
        let indices = [i, j, k];
        let m: [f64; 3] = std::array::from_fn(|a| {
            if indices[a] <= (dims[a] - 1) / 2 {
                indices[a] as f64
            } else {
                indices[a] as f64 - dims[a] as f64
            }
        });
        let g2 = (0..3)
            .map(|a| (0..3).map(|j| b[a][j] * m[j]).sum::<f64>().powi(2))
            .sum::<f64>();
        if !g2.is_finite() {
            return Err(PhysicsError::Unrepresentable);
        }
        if (i, j, k) != (0, 0, 0) {
            let kernel = 4.0 * PI / g2;
            energy += kernel * z.norm_sqr();
        }
    }
    energy *= 0.5 * cell.volume_bohr3();
    if !energy.is_finite() {
        return Err(PhysicsError::Unrepresentable);
    }
    Ok((Hartree(energy), reciprocal))
}
