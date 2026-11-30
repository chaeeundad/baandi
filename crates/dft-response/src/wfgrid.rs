//! R4A-PROJECTORS (`docs/roadmap/crpa-r4-design.md` section 3): Wannier
//! functions of a subspace gauge on a real-space grid of the Born-von Karman
//! (BvK) supercell, restricted to a box of whole cells.
//!
//! Convention (cell-normalized Bloch states, normalization over the BvK
//! supercell of `N_k` cells):
//!
//! ```text
//! psi_mk(r) = Omega^-1/2 sum_G c_mk(G) exp(i (k + G) . r),
//! w_iR(r)   = (1/N_k) sum_k exp(-i k . R) sum_{m in W(k)} U_mi(k) psi_mk(r),
//! integral_BvK |w_i0|^2 = 1.
//! ```
//!
//! `k` is the Bloch vector of the coefficients (the basis vector, the mesh
//! point wrapped to `[-1/2, 1/2)^3`); because `exp(-i G0 . R) = 1` for lattice
//! `R`, the result equals the sum over mesh points (periodic gauge).
//!
//! Exactness: on a grid that holds every Miller difference of the orbital
//! spheres (the density grid), the discrete sum over the full BvK supercell
//! of a product of two such functions equals the integral up to roundoff, so
//! the supercell norm and `M^0_ij(G = 0) = integral_BvK conj(w_i0) w_j0` are
//! exact checks (gates 1e-10). Pure numerical core: no I/O, serde or logging;
//! lengths in Bohr, functions in Bohr^-3/2.
use crate::{ResponseError, input, numerical, pair::Plan};
use dft_numerics::linalg::{ComplexMatrix, MatrixOp, gemm};
use num_complex::Complex64;
use std::f64::consts::TAU;

/// Bloch coefficients of every mesh k (canonical mesh order).
#[derive(Clone, Copy, Debug)]
pub struct BlochSet<'a> {
    /// Basis Bloch vector of the coefficients (fractional, reciprocal basis).
    pub k_basis_fractional: &'a [[f64; 3]],
    /// Miller indices of the coefficient rows per k.
    pub miller: &'a [Vec<[i32; 3]>],
    /// Cell-normalized coefficients per k (`N_pw x N_bands`).
    pub coefficients: &'a [ComplexMatrix],
}

/// A box of whole cells of the BvK supercell, sampled by the cell grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GridBox {
    /// Grid points per primitive cell along each lattice vector.
    pub dims: [usize; 3],
    /// Lattice coordinates of the first cell of the box.
    pub first_cell: [i32; 3],
    /// Cells of the box along each lattice vector.
    pub cells: [usize; 3],
}
impl GridBox {
    /// The home cell plus `margin` cells on each side, capped by the
    /// supercell (`cells_a = min(2 margin + 1, N_a)`; no point twice).
    pub fn home_with_margin(mesh: [usize; 3], dims: [usize; 3], margin: usize) -> Self {
        let cells: [usize; 3] = std::array::from_fn(|a| (2 * margin + 1).min(mesh[a]).max(1));
        Self {
            dims,
            first_cell: std::array::from_fn(|a| -(((cells[a] - 1) / 2) as i32)),
            cells,
        }
    }
    /// The full BvK supercell (cells `0..N_a`).
    pub fn supercell(mesh: [usize; 3], dims: [usize; 3]) -> Self {
        Self {
            dims,
            first_cell: [0; 3],
            cells: mesh,
        }
    }
    /// Grid points along each axis of the box.
    pub fn points(&self) -> [usize; 3] {
        std::array::from_fn(|a| self.cells[a] * self.dims[a])
    }
    pub fn len(&self) -> usize {
        self.points().iter().product()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Fractional (lattice) coordinates of box point `(x, y, z)`.
    pub fn fractional(&self, index: [usize; 3]) -> [f64; 3] {
        std::array::from_fn(|a| self.first_cell[a] as f64 + index[a] as f64 / self.dims[a] as f64)
    }
}

/// Wannier functions of the home cell on a [`GridBox`] (row-major
/// `[x][y][z]` over the box points, Bohr^-3/2).
#[derive(Clone, Debug)]
pub struct WannierGrid {
    pub grid_box: GridBox,
    /// `values[i]` holds `w_i0(r)` at every box point.
    pub values: Vec<Vec<Complex64>>,
    /// Volume per grid point `Omega / (n1 n2 n3)` (Bohr^3).
    pub volume_element_bohr3: f64,
}

/// Evaluate `w_i0(r)` for every orbital of the gauge `gauges[k]`
/// (`|W(k)| x N_orb`, rows = `windows[k]`) on `grid_box`.
pub fn wannier_on_box(
    mesh: [usize; 3],
    volume_bohr3: f64,
    bloch: BlochSet<'_>,
    windows: &[Vec<usize>],
    gauges: &[ComplexMatrix],
    grid_box: GridBox,
) -> Result<WannierGrid, ResponseError> {
    let nk = mesh.iter().product::<usize>();
    if nk == 0
        || bloch.k_basis_fractional.len() != nk
        || bloch.miller.len() != nk
        || bloch.coefficients.len() != nk
        || windows.len() != nk
        || gauges.len() != nk
    {
        return Err(input("wfgrid: mesh and per-k data lengths differ"));
    }
    if !volume_bohr3.is_finite() || volume_bohr3 <= 0.0 || grid_box.dims.contains(&0) {
        return Err(input("wfgrid: positive volume and grid required"));
    }
    if grid_box.cells.contains(&0) {
        return Err(input("wfgrid: empty box"));
    }
    let n_orb = gauges[0].cols();
    if n_orb == 0 {
        return Err(input("wfgrid: empty gauge"));
    }
    // Alias-free products: the Miller span of all spheres must fit the grid.
    for a in 0..3 {
        let (lo, hi) = bloch
            .miller
            .iter()
            .flatten()
            .fold((i32::MAX, i32::MIN), |(lo, hi), m| {
                (lo.min(m[a]), hi.max(m[a]))
            });
        if lo > hi || (hi - lo) as usize >= grid_box.dims[a] {
            return Err(input(format!(
                "wfgrid: grid {:?} cannot hold the Miller differences (axis {a}: {lo}..={hi}); use the density grid",
                grid_box.dims
            )));
        }
    }
    let cell_len: usize = grid_box.dims.iter().product();
    let points = grid_box.points();
    let box_len = grid_box.len();
    let scale = 1.0 / (nk as f64 * volume_bohr3.sqrt());
    let mut values = vec![vec![Complex64::default(); box_len]; n_orb];
    let mut fields: Vec<Complex64> = Vec::new();
    // Per-axis phase factors exp(i 2 pi k_a x_a) along the box.
    let mut phase_axis: [Vec<Complex64>; 3] = Default::default();
    for k in 0..nk {
        let coeff = &bloch.coefficients[k];
        let window = &windows[k];
        let gauge = &gauges[k];
        if coeff.rows() != bloch.miller[k].len() || gauge.rows() != window.len() {
            return Err(input(format!("wfgrid: shape mismatch at k {k}")));
        }
        if gauge.cols() != n_orb {
            return Err(input("wfgrid: orbital count differs between k points"));
        }
        let mut c_win = ComplexMatrix::zeros(coeff.rows(), window.len()).map_err(numerical)?;
        for (col, &b) in window.iter().enumerate() {
            if b >= coeff.cols() {
                return Err(input("wfgrid: window band beyond the coefficients"));
            }
            c_win.column_mut(col).copy_from_slice(coeff.column(b));
        }
        // d_i(G) = sum_m c_m(G) U_mi: the periodic part of the k component.
        let d = gemm(&c_win, MatrixOp::Identity, gauge, MatrixOp::Identity).map_err(numerical)?;
        let mut plan = Plan::new(grid_box.dims, &bloch.miller[k], [0; 3])?;
        plan.to_real(&d, 0..n_orb, &mut fields)?;
        let kb = bloch.k_basis_fractional[k];
        for a in 0..3 {
            phase_axis[a] = (0..points[a])
                .map(|x| {
                    let frac = grid_box.first_cell[a] as f64 + x as f64 / grid_box.dims[a] as f64;
                    Complex64::from_polar(1.0, TAU * kb[a] * frac)
                })
                .collect();
        }
        for (i, out) in values.iter_mut().enumerate() {
            let field = &fields[i * cell_len..(i + 1) * cell_len];
            for x in 0..points[0] {
                let cx = x % grid_box.dims[0];
                let px = phase_axis[0][x] * scale;
                for y in 0..points[1] {
                    let cy = y % grid_box.dims[1];
                    let pxy = px * phase_axis[1][y];
                    let row = (x * points[1] + y) * points[2];
                    let cell_row = (cx * grid_box.dims[1] + cy) * grid_box.dims[2];
                    for z in 0..points[2] {
                        let cz = z % grid_box.dims[2];
                        out[row + z] += pxy * phase_axis[2][z] * field[cell_row + cz];
                    }
                }
            }
        }
    }
    Ok(WannierGrid {
        grid_box,
        values,
        volume_element_bohr3: volume_bohr3 / cell_len as f64,
    })
}

impl WannierGrid {
    /// `O_ij = sum_box conj(w_i) w_j dV`; on the full supercell this is
    /// `M^0_ij(G = 0)`, which equals `delta_ij` for orthonormal functions.
    pub fn overlap(&self) -> Result<ComplexMatrix, ResponseError> {
        let n = self.values.len();
        let mut out = ComplexMatrix::zeros(n, n).map_err(numerical)?;
        for i in 0..n {
            for j in 0..n {
                let s: Complex64 = self.values[i]
                    .iter()
                    .zip(&self.values[j])
                    .map(|(a, b)| a.conj() * b)
                    .sum();
                out[(i, j)] = s * self.volume_element_bohr3;
            }
        }
        Ok(out)
    }
    /// `sum_box |w_i|^2 dV` per orbital.
    pub fn norms(&self) -> Vec<f64> {
        self.values
            .iter()
            .map(|v| v.iter().map(|z| z.norm_sqr()).sum::<f64>() * self.volume_element_bohr3)
            .collect()
    }
    /// Centers `sum r |w_i|^2 / sum |w_i|^2` over the box (Cartesian Bohr;
    /// `lattice_vectors_bohr[a]` is the lattice vector `a_a`).
    pub fn centers_bohr(&self, lattice_vectors_bohr: [[f64; 3]; 3]) -> Vec<[f64; 3]> {
        let p = self.grid_box.points();
        self.values
            .iter()
            .map(|v| {
                let mut num = [0.0_f64; 3];
                let mut den = 0.0_f64;
                for x in 0..p[0] {
                    for y in 0..p[1] {
                        for z in 0..p[2] {
                            let w = v[(x * p[1] + y) * p[2] + z].norm_sqr();
                            let f = self.grid_box.fractional([x, y, z]);
                            for (c, n) in num.iter_mut().enumerate() {
                                *n += w
                                    * (f[0] * lattice_vectors_bohr[0][c]
                                        + f[1] * lattice_vectors_bohr[1][c]
                                        + f[2] * lattice_vectors_bohr[2][c]);
                            }
                            den += w;
                        }
                    }
                }
                num.map(|n| n / den)
            })
            .collect()
    }
}
