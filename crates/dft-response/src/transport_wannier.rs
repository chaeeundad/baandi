//! Transport T2 (opt-in): Wannier-interpolated degenerate-subspace CRTA for an
//! isolated band manifold (ALCHEM Lab proposal on PR #239; design note
//! `docs/research/transport-t2-wannier-subspace.md`).
//!
//! From an orthonormal real-space Hamiltonian H(R) of an isolated manifold
//! (`subspace::RealSpaceHamiltonian`, Hartree), H(k) and dH/dk_a are evaluated
//! analytically on a dense Gamma-centred grid:
//!   H(k)      = sum_R (1/g_R) exp(2 pi i k.R) H(R)
//!   dH/dk_a   = sum_R (1/g_R) i (A R)_a exp(2 pi i k.R) H(R)      (Ha * Bohr)
//! with A the lattice columns (Bohr) and k fractional. Each H(k) is
//! diagonalised; eigenvalues closer than `degeneracy_tolerance_ha` (chained,
//! ascending) form one cluster, whose d x d velocity matrices U_c^H dH_a U_c
//! enter `transport::solve_subspace_crta` with weight 1 / N_grid. Within a
//! cluster the trace Tr[V_a V_b] does not depend on the eigenbasis or on the
//! Wannier gauge convention (the k-dependent gauge terms are proportional to
//! energy differences inside the cluster, which vanish for exact degeneracy and
//! are bounded by the tolerance otherwise). Clusters farther than the thermal
//! window from mu are skipped (their -df/de is below exp(-window)).
//! Nothing here reads or writes files.

use crate::subspace::RealSpaceHamiltonian;
use crate::transport::{
    OnsagerSolutionAu, SingularL0Info, SubspaceClusterTerm, solve_subspace_crta,
};
use crate::{ResponseError, input, numerical};
use dft_numerics::linalg::{ComplexMatrix, hermitian_eigh};
use dft_numerics::{Fft3d, RustFftPlan3d};
use dft_physics::data::Array3;
use num_complex::Complex64;
use std::f64::consts::TAU;

/// Settings of the dense-grid evaluation.
#[derive(Clone, Copy, Debug)]
pub struct WannierSubspaceSettings {
    /// Gamma-centred interpolation grid (each >= 1).
    pub grid: [usize; 3],
    /// Chained eigenvalue gap at or below which levels form one cluster (Ha).
    pub degeneracy_tolerance_ha: f64,
    /// Clusters with |e - mu| > window * k_B T are skipped.
    pub thermal_window_kt: f64,
    pub singular_rcond: f64,
}

/// Diagnostics of one evaluation.
#[derive(Clone, Debug)]
pub struct WannierSubspaceReport {
    pub solution: Result<OnsagerSolutionAu, SingularL0Info>,
    pub grid_points: usize,
    pub clusters_in_window: usize,
    pub multi_level_clusters_in_window: usize,
    pub max_cluster_dim: usize,
    /// Largest energy spread (max - min) inside a multi-level cluster in the window (Ha).
    pub max_cluster_spread_ha: f64,
    /// Lowest and highest interpolated eigenvalue over the grid (Ha).
    pub band_min_ha: f64,
    pub band_max_ha: f64,
}

fn validate_hr(hr: &RealSpaceHamiltonian) -> Result<(), ResponseError> {
    let n = hr.num_wann;
    if n == 0
        || hr.points.is_empty()
        || hr.points.len() != hr.hoppings.len()
        || hr
            .points
            .iter()
            .any(|p| p.degeneracy == 0 || p.r.contains(&i32::MIN))
        || hr.hoppings.iter().any(|h| {
            h.rows() != n || h.cols() != n || (0..n).any(|i| (0..n).any(|j| !h[(i, j)].is_finite()))
        })
        || hr.hermiticity_defect() > 1e-10
    {
        return Err(input("wannier_subspace: invalid or non-Hermitian H(R)"));
    }
    Ok(())
}

// Unscaled positive-exponent inverse FFT, exactly the phase in the pointwise
// sum below. Different WS images can fold onto the same grid index. Apply
// i A R before folding, using the signed physical vector for each image.
fn fourier_grid(
    hr: &RealSpaceHamiltonian,
    lat: [[f64; 3]; 3],
    grid: [usize; 3],
) -> Result<Vec<Array3<Complex64>>, ResponseError> {
    let mut plan = RustFftPlan3d::new(grid).map_err(numerical)?;
    let mut scratch = Array3::zeros(grid);
    let mut fields = Vec::new();
    for j in 0..hr.num_wann {
        for i in 0..=j {
            for component in 0..4 {
                let mut field = Array3::zeros(grid);
                for (p, h) in hr.points.iter().zip(&hr.hoppings) {
                    let idx = std::array::from_fn::<_, 3, _>(|b| {
                        (p.r[b] as i64).rem_euclid(grid[b] as i64) as usize
                    });
                    let mut val = h[(i, j)] / p.degeneracy as f64;
                    if component != 0 {
                        let r = (0..3)
                            .map(|b| lat[b][component - 1] * f64::from(p.r[b]))
                            .sum();
                        val *= Complex64::new(0., r);
                    }
                    field[idx] += val;
                }
                plan.transform_in_place(&mut field, &mut scratch, true)
                    .map_err(numerical)?;
                fields.push(field);
            }
        }
    }
    Ok(fields)
}

fn sample(
    fields: &[Array3<Complex64>],
    idx: [usize; 3],
    h: &mut ComplexMatrix,
    dh: &mut [ComplexMatrix; 3],
) {
    let mut entries = fields.iter();
    for j in 0..h.rows() {
        for i in 0..=j {
            for m in std::iter::once(&mut *h).chain(dh.iter_mut()) {
                let mut z = entries.next().expect("four fields per triangular entry")[idx];
                if i == j {
                    z.im = 0.;
                }
                m[(i, j)] = z;
                m[(j, i)] = z.conj();
            }
        }
    }
}

/// H(k) and dH/dk_a (Cartesian, Ha * Bohr) at fractional k.
pub fn hamiltonian_and_gradient(
    hr: &RealSpaceHamiltonian,
    lattice_columns_bohr: [[f64; 3]; 3],
    k_fractional: [f64; 3],
) -> Result<(ComplexMatrix, [ComplexMatrix; 3]), ResponseError> {
    validate_hr(hr)?;
    if lattice_columns_bohr
        .iter()
        .flatten()
        .chain(k_fractional.iter())
        .any(|x| !x.is_finite())
    {
        return Err(input("wannier_subspace: non-finite lattice or k"));
    }
    let n = hr.num_wann;
    let mut h = ComplexMatrix::zeros(n, n).map_err(numerical)?;
    let mut dh = [
        ComplexMatrix::zeros(n, n).map_err(numerical)?,
        ComplexMatrix::zeros(n, n).map_err(numerical)?,
        ComplexMatrix::zeros(n, n).map_err(numerical)?,
    ];
    for (pt, h_r) in hr.points.iter().zip(&hr.hoppings) {
        let r = [pt.r[0] as f64, pt.r[1] as f64, pt.r[2] as f64];
        let arg = TAU * (k_fractional[0] * r[0] + k_fractional[1] * r[1] + k_fractional[2] * r[2]);
        let w = Complex64::from_polar(1.0 / pt.degeneracy as f64, arg);
        // Cartesian R = A r, A columns are the lattice vectors.
        let rc = [
            lattice_columns_bohr[0][0] * r[0]
                + lattice_columns_bohr[1][0] * r[1]
                + lattice_columns_bohr[2][0] * r[2],
            lattice_columns_bohr[0][1] * r[0]
                + lattice_columns_bohr[1][1] * r[1]
                + lattice_columns_bohr[2][1] * r[2],
            lattice_columns_bohr[0][2] * r[0]
                + lattice_columns_bohr[1][2] * r[1]
                + lattice_columns_bohr[2][2] * r[2],
        ];
        for j in 0..n {
            for i in 0..n {
                let t = h_r[(i, j)] * w;
                h[(i, j)] += t;
                for a in 0..3 {
                    dh[a][(i, j)] += Complex64::new(0.0, rc[a]) * t;
                }
            }
        }
    }
    for m in std::iter::once(&mut h).chain(dh.iter_mut()) {
        for j in 0..n {
            for i in 0..j {
                let avg = 0.5 * (m[(i, j)] + m[(j, i)].conj());
                m[(i, j)] = avg;
                m[(j, i)] = avg.conj();
            }
            m[(j, j)] = Complex64::new(m[(j, j)].re, 0.0);
        }
    }
    Ok((h, dh))
}

/// Cluster terms at one k-point: chained degeneracy grouping of the ascending
/// eigenvalues of `h`, velocity matrices U_c^H dH_a U_c. Returns the terms and,
/// for each, the energy spread (max - min, Ha) of its levels.
pub fn cluster_terms_at_k(
    h: &ComplexMatrix,
    dh: &[ComplexMatrix; 3],
    k_weight: f64,
    degeneracy_tolerance_ha: f64,
) -> Result<Vec<(SubspaceClusterTerm, f64)>, ResponseError> {
    if !degeneracy_tolerance_ha.is_finite() || degeneracy_tolerance_ha < 0.0 {
        return Err(input(
            "transport wannier_subspace: degeneracy tolerance must be finite and >= 0",
        ));
    }
    let n = h.rows();
    if n == 0 || h.cols() != n || dh.iter().any(|m| m.rows() != n || m.cols() != n) {
        return Err(input(
            "wannier_subspace: incompatible H and velocity dimensions",
        ));
    }
    let (evals, vecs) = hermitian_eigh(h).map_err(numerical)?;
    let mut out = Vec::new();
    let mut start = 0;
    while start < n {
        let mut end = start + 1;
        while end < n && evals[end] - evals[end - 1] <= degeneracy_tolerance_ha {
            end += 1;
        }
        let d = end - start;
        let mut v = [
            ComplexMatrix::zeros(d, d).map_err(numerical)?,
            ComplexMatrix::zeros(d, d).map_err(numerical)?,
            ComplexMatrix::zeros(d, d).map_err(numerical)?,
        ];
        for a in 0..3 {
            for p in 0..d {
                for q in 0..d {
                    let mut s = Complex64::new(0.0, 0.0);
                    for i in 0..n {
                        let ui = vecs[(i, start + p)].conj();
                        if ui == Complex64::new(0.0, 0.0) {
                            continue;
                        }
                        let mut t = Complex64::new(0.0, 0.0);
                        for j in 0..n {
                            t += dh[a][(i, j)] * vecs[(j, start + q)];
                        }
                        s += ui * t;
                    }
                    v[a][(p, q)] = s;
                }
            }
        }
        let energy = evals[start..end].iter().sum::<f64>() / d as f64;
        out.push((
            SubspaceClusterTerm {
                energy_ha: energy,
                k_weight,
                velocity_matrices: v,
            },
            evals[end - 1] - evals[start],
        ));
        start = end;
    }
    Ok(out)
}

/// Dense-grid Wannier-subspace CRTA at one (mu, T).
pub fn wannier_subspace_crta(
    hr: &RealSpaceHamiltonian,
    lattice_columns_bohr: [[f64; 3]; 3],
    volume_bohr3: f64,
    mu_ha: f64,
    kbt_ha: f64,
    settings: WannierSubspaceSettings,
) -> Result<WannierSubspaceReport, ResponseError> {
    let [n1, n2, n3] = settings.grid;
    if n1 == 0 || n2 == 0 || n3 == 0 {
        return Err(input(
            "transport wannier_subspace: grid dimensions must be >= 1",
        ));
    }
    if !(settings.thermal_window_kt.is_finite() && settings.thermal_window_kt > 0.0) {
        return Err(input(
            "transport wannier_subspace: thermal window must be finite and > 0",
        ));
    }
    if !(kbt_ha.is_finite() && kbt_ha > 0.0 && mu_ha.is_finite()) {
        return Err(input(
            "transport wannier_subspace: need finite mu and k_B T > 0",
        ));
    }
    validate_hr(hr)?;
    let n = hr.num_wann;
    let n_tot = n1
        .checked_mul(n2)
        .and_then(|v| v.checked_mul(n3))
        .ok_or_else(|| input("grid overflow"))?;
    if n > 3
        || settings.grid.iter().any(|&n| n > 120)
        || !volume_bohr3.is_finite()
        || volume_bohr3 <= 0.
        || lattice_columns_bohr
            .iter()
            .flatten()
            .any(|v| !v.is_finite())
    {
        return Err(input(
            "wannier_subspace: invalid cell or grid outside O 2p scope",
        ));
    }
    if !settings.degeneracy_tolerance_ha.is_finite()
        || settings.degeneracy_tolerance_ha < 0.
        || !(settings.singular_rcond > 0. && settings.singular_rcond < 1.)
    {
        return Err(input(
            "wannier_subspace: invalid clustering or conditioning tolerance",
        ));
    }
    let fields = fourier_grid(hr, lattice_columns_bohr, settings.grid)?;
    let mut h = ComplexMatrix::zeros(n, n).map_err(numerical)?;
    let mut dh = [h.clone(), h.clone(), h.clone()];
    let wk = 1.0 / n_tot as f64;
    let window = settings.thermal_window_kt * kbt_ha;
    let mut terms = Vec::new();
    let (mut multi, mut max_dim, mut max_spread) = (0usize, 0usize, 0.0f64);
    let (mut bmin, mut bmax) = (f64::INFINITY, f64::NEG_INFINITY);
    for i1 in 0..n1 {
        for i2 in 0..n2 {
            for i3 in 0..n3 {
                sample(&fields, [i1, i2, i3], &mut h, &mut dh);
                for (term, spread) in
                    cluster_terms_at_k(&h, &dh, wk, settings.degeneracy_tolerance_ha)?
                {
                    bmin = bmin.min(term.energy_ha - 0.5 * spread);
                    bmax = bmax.max(term.energy_ha + 0.5 * spread);
                    if (term.energy_ha - mu_ha).abs() > window {
                        continue;
                    }
                    let d = term.velocity_matrices[0].rows();
                    max_dim = max_dim.max(d);
                    if d > 1 {
                        multi += 1;
                        max_spread = max_spread.max(spread);
                    }
                    terms.push(term);
                }
            }
        }
    }
    let solution =
        solve_subspace_crta(&terms, volume_bohr3, mu_ha, kbt_ha, settings.singular_rcond)?;
    Ok(WannierSubspaceReport {
        solution,
        grid_points: n_tot,
        clusters_in_window: terms.len(),
        multi_level_clusters_in_window: multi,
        max_cluster_dim: max_dim,
        max_cluster_spread_ha: max_spread,
        band_min_ha: bmin,
        band_max_ha: bmax,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::subspace::WsPoint;

    #[test]
    fn fft_matches_pointwise_gradient_for_folded_images_and_skew_cell() {
        // ±2 alias on this mesh. The gradient must use the original R.
        let mut t = ComplexMatrix::zeros(2, 2).unwrap();
        t[(0, 0)] = Complex64::new(0.04, -0.07);
        t[(1, 0)] = Complex64::new(-0.03, 0.01);
        t[(0, 1)] = Complex64::new(0.02, 0.09);
        let mut adj = t.clone();
        for i in 0..2 {
            for j in 0..2 {
                adj[(i, j)] = t[(j, i)].conj();
            }
        }
        let hr = RealSpaceHamiltonian {
            num_wann: 2,
            mesh: [4; 3],
            points: vec![
                WsPoint {
                    r: [2, 0, 0],
                    degeneracy: 2,
                },
                WsPoint {
                    r: [-2, 0, 0],
                    degeneracy: 2,
                },
            ],
            hoppings: vec![t, adj],
        };
        let lat = [[1., -2., 3.], [0., 2., 0.], [0., 0., 3.]];
        let fields = fourier_grid(&hr, lat, [4, 2, 2]).unwrap();
        for k in 0..4 {
            let (h, dh) = hamiltonian_and_gradient(&hr, lat, [k as f64 / 4., 0., 0.]).unwrap();
            let mut out = h.clone();
            let mut grad = dh.clone();
            sample(&fields, [k, 0, 0], &mut out, &mut grad);
            for (got, want) in std::iter::once(&out)
                .chain(&grad)
                .zip(std::iter::once(&h).chain(&dh))
            {
                for i in 0..2 {
                    for j in 0..2 {
                        assert!((got[(i, j)] - want[(i, j)]).norm() < 1e-14);
                    }
                }
            }
        }
        let mut bad = hr;
        bad.points[1].degeneracy = 0;
        assert!(hamiltonian_and_gradient(&bad, lat, [0.; 3]).is_err());
        bad.points.pop();
        assert!(hamiltonian_and_gradient(&bad, lat, [0.; 3]).is_err());
    }
}
