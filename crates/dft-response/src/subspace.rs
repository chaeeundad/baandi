//! R4a (`docs/roadmap/rpa-crpa-plan.md` 2.8, 2.11; ADR 0059): atomic-orbital
//! projection onto a band window, Loewdin orthonormalization, subspace weights
//! `p_mk` (for R5 cRPA projector exclusion), Wigner-Seitz supercell hoppings
//! `H(R)` and Wannier band interpolation.
//!
//! Pure numerical core: no I/O, serde or logging. Hartree atomic units
//! throughout (energies in Ha, lengths in Bohr, fractional k in `[0, 1)`).
use crate::wannier::{BVectorSet, KNeighbor};
use crate::{ResponseError, input, numerical};
use dft_numerics::linalg::{ComplexMatrix, MatrixOp, gemm, hermitian_eigh};
use num_complex::Complex64;
use std::collections::BTreeMap;
use std::f64::consts::TAU;

/// Default lower bound on the smallest eigenvalue of the projection overlap
/// `S = A^H A`. Overlaps at or below this value indicate a rank-deficient trial
/// orbital set in the chosen band window and are rejected.
pub const DEFAULT_SINGULAR_TOLERANCE: f64 = 1e-10;

/// Default maximum iterations for SMV frozen-window disentanglement.
pub const DEFAULT_DISENTANGLE_MAX_ITER: usize = 200;

/// Default linear mixing factor in `(0, 1]` for SMV disentanglement.
pub const DEFAULT_DISENTANGLE_MIX: f64 = 0.5;

/// Default convergence tolerance on `|Delta Omega_I|` (Bohr^2) for SMV disentanglement.
pub const DEFAULT_DISENTANGLE_TOL: f64 = 1e-10;

/// Settings for Souza-Marzari-Vanderbilt (PRB 65, 035109) inner frozen-window
/// disentanglement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DisentangleOptions {
    pub max_iter: usize,
    pub mix: f64,
    pub conv_tol: f64,
    pub singular_tol: f64,
}

impl Default for DisentangleOptions {
    fn default() -> Self {
        Self {
            max_iter: DEFAULT_DISENTANGLE_MAX_ITER,
            mix: DEFAULT_DISENTANGLE_MIX,
            conv_tol: DEFAULT_DISENTANGLE_TOL,
            singular_tol: DEFAULT_SINGULAR_TOLERANCE,
        }
    }
}

/// Convergence and frozen-band preservation report of [`disentangle_frozen_window`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DisentangleReport {
    pub initial_omega_i_bohr2: f64,
    pub final_omega_i_bohr2: f64,
    pub iterations: usize,
    pub converged: bool,
    pub max_frozen_eigenvalue_error_ha: f64,
    pub max_frozen_weight_defect: f64,
}

/// Projection and Loewdin orthonormalization result at a single k-point.
#[derive(Clone, Debug)]
pub struct KProjection {
    /// 0-based band indices included in the projection window (strictly ascending).
    pub window_bands: Vec<usize>,
    /// Raw overlap matrix `A_mn = <psi_m | g_n>` (`N_win x N_orb`, dimensionless).
    pub overlap_raw: ComplexMatrix,
    /// Loewdin-orthonormalized gauge `U = A S^{-1/2}` (`N_win x N_orb`, semi-unitary).
    pub gauge: ComplexMatrix,
    /// Eigenvalues of `S = A^H A` in ascending order (dimensionless).
    pub overlap_eigenvalues: Vec<f64>,
    /// `max_{i,j} |(U^H U - I)_ij|`.
    pub orthonormality_defect: f64,
    /// `1 - (1 / N_orb) Tr(S)` (fraction of trial orbitals outside the window).
    pub spilling: f64,
    /// Per-band subspace weights `p_m = sum_i |U_mi|^2` for every band at this k
    /// (`0.0` outside `window_bands`). Exact sum rule: `sum_m p_m = N_orb`.
    pub band_weights: Vec<f64>,
    /// Projected Hamiltonian `H^(W)(k) = U^H diag(eps_win) U` (`N_orb x N_orb`, Ha,
    /// explicitly Hermitized).
    pub hamiltonian_k: ComplexMatrix,
    /// Maximum antisymmetric entry dropped when Hermitizing `H^(W)(k)` (Ha).
    pub hermiticity_defect: f64,
}

/// Project `trial` orbitals (`N_pw x N_orb`) onto the `window_bands` columns of
/// `bloch` (`N_pw x N_bands`) and Loewdin-orthonormalize via `S = A^H A`.
pub fn project_k(
    bloch: &ComplexMatrix,
    eigenvalues: &[f64],
    trial: &ComplexMatrix,
    window_bands: &[usize],
    singular_tol: f64,
) -> Result<KProjection, ResponseError> {
    let n_pw = bloch.rows();
    let n_bands = bloch.cols();
    let n_orb = trial.cols();
    let n_win = window_bands.len();
    if n_pw == 0 || n_bands == 0 || n_orb == 0 {
        return Err(input("subspace: empty basis, band set or trial orbitals"));
    }
    if trial.rows() != n_pw {
        return Err(input(format!(
            "subspace: trial row count {} does not match Bloch basis {}",
            trial.rows(),
            n_pw
        )));
    }
    if eigenvalues.len() != n_bands {
        return Err(input(format!(
            "subspace: eigenvalue count {} does not match band columns {}",
            eigenvalues.len(),
            n_bands
        )));
    }
    if !singular_tol.is_finite() || singular_tol <= 0.0 {
        return Err(input(
            "subspace: singular tolerance must be finite and positive",
        ));
    }
    if n_win < n_orb {
        return Err(input(format!(
            "subspace: window has {n_win} bands, fewer than {n_orb} trial orbitals"
        )));
    }
    if eigenvalues.iter().any(|e| !e.is_finite()) {
        return Err(input("subspace: non-finite eigenvalue"));
    }
    for (idx, &b) in window_bands.iter().enumerate() {
        if b >= n_bands {
            return Err(input(format!(
                "subspace: window band index {b} out of range (n_bands = {n_bands})"
            )));
        }
        if idx > 0 && b <= window_bands[idx - 1] {
            return Err(input(
                "subspace: window band indices must be strictly ascending",
            ));
        }
    }

    // Gather window Bloch columns into a contiguous matrix C_win (N_pw x N_win).
    let mut c_win = ComplexMatrix::zeros(n_pw, n_win).map_err(numerical)?;
    for (col, &b) in window_bands.iter().enumerate() {
        c_win.column_mut(col).copy_from_slice(bloch.column(b));
    }

    // A = C_win^H * G  (N_win x N_orb)
    let overlap_raw =
        gemm(&c_win, MatrixOp::Adjoint, trial, MatrixOp::Identity).map_err(numerical)?;

    // S = A^H * A  (N_orb x N_orb), explicitly Hermitized.
    let mut s = gemm(
        &overlap_raw,
        MatrixOp::Adjoint,
        &overlap_raw,
        MatrixOp::Identity,
    )
    .map_err(numerical)?;
    hermitize_in_place(&mut s);

    let trace_s: f64 = (0..n_orb).map(|i| s[(i, i)].re).sum();
    let spilling = 1.0 - trace_s / (n_orb as f64);

    let (overlap_eigenvalues, evecs) = hermitian_eigh(&s).map_err(numerical)?;
    let min_ev = overlap_eigenvalues[0];
    if !min_ev.is_finite() || min_ev <= singular_tol {
        return Err(numerical(format!(
            "projection overlap S = A^H A is rank-deficient (min eigenvalue {min_ev:.3e} <= {singular_tol:.3e})"
        )));
    }

    // S^{-1/2} = V diag(lambda^{-1/2}) V^H
    let mut v_scaled = ComplexMatrix::zeros(n_orb, n_orb).map_err(numerical)?;
    for j in 0..n_orb {
        let factor = overlap_eigenvalues[j].powf(-0.5);
        for i in 0..n_orb {
            v_scaled[(i, j)] = evecs[(i, j)] * factor;
        }
    }
    let inv_sqrt =
        gemm(&v_scaled, MatrixOp::Identity, &evecs, MatrixOp::Adjoint).map_err(numerical)?;

    // U = A * S^{-1/2}  (N_win x N_orb)
    let gauge = gemm(
        &overlap_raw,
        MatrixOp::Identity,
        &inv_sqrt,
        MatrixOp::Identity,
    )
    .map_err(numerical)?;

    // Verify U^H U = I
    let u_gram = gemm(&gauge, MatrixOp::Adjoint, &gauge, MatrixOp::Identity).map_err(numerical)?;
    let mut orthonormality_defect = 0.0_f64;
    for j in 0..n_orb {
        for i in 0..n_orb {
            let target = if i == j {
                Complex64::new(1.0, 0.0)
            } else {
                Complex64::default()
            };
            orthonormality_defect = orthonormality_defect.max((u_gram[(i, j)] - target).norm());
        }
    }

    // Per-band subspace weights p_m = sum_i |U_mi|^2
    let mut band_weights = vec![0.0_f64; n_bands];
    for (row, &b) in window_bands.iter().enumerate() {
        let mut w = 0.0;
        for i in 0..n_orb {
            w += gauge[(row, i)].norm_sqr();
        }
        band_weights[b] = w;
    }

    // H^(W)(k) = U^H diag(eps_win) U
    let mut eu = ComplexMatrix::zeros(n_win, n_orb).map_err(numerical)?;
    for (row, &b) in window_bands.iter().enumerate() {
        let e = eigenvalues[b];
        for j in 0..n_orb {
            eu[(row, j)] = gauge[(row, j)] * e;
        }
    }
    let mut hamiltonian_k =
        gemm(&gauge, MatrixOp::Adjoint, &eu, MatrixOp::Identity).map_err(numerical)?;
    let hermiticity_defect = hermitize_in_place(&mut hamiltonian_k);

    Ok(KProjection {
        window_bands: window_bands.to_vec(),
        overlap_raw,
        gauge,
        overlap_eigenvalues,
        orthonormality_defect,
        spilling,
        band_weights,
        hamiltonian_k,
        hermiticity_defect,
    })
}

/// Raw projection matrix over ALL bands (`N_bands x N_orb`), used for total
/// atomic-orbital populations (`projwfc.x`-comparable) independent of window.
pub fn raw_overlap_all_bands(
    bloch: &ComplexMatrix,
    trial: &ComplexMatrix,
) -> Result<ComplexMatrix, ResponseError> {
    if bloch.rows() != trial.rows() || bloch.rows() == 0 {
        return Err(input("subspace: incompatible Bloch and trial dimensions"));
    }
    gemm(bloch, MatrixOp::Adjoint, trial, MatrixOp::Identity).map_err(numerical)
}

/// Symmetrize a square matrix in place to `(M + M^H)/2`, returning the largest
/// dropped antisymmetric entry norm.
fn hermitize_in_place(m: &mut ComplexMatrix) -> f64 {
    let n = m.rows();
    debug_assert_eq!(n, m.cols());
    let mut defect = 0.0_f64;
    for j in 0..n {
        let d = m[(j, j)];
        defect = defect.max(d.im.abs());
        m[(j, j)] = Complex64::new(d.re, 0.0);
        for i in (j + 1)..n {
            let a = m[(i, j)];
            let b = m[(j, i)];
            defect = defect.max((a - b.conj()).norm() * 0.5);
            let avg = (a + b.conj()) * 0.5;
            m[(i, j)] = avg;
            m[(j, i)] = avg.conj();
        }
    }
    defect
}

/// Projected populations per orbital across a k-point mesh.
/// Returns `(raw_in_window, lowdin_in_window)` for each orbital.
/// `k_weights` should sum to 1 (or any positive normalized weights).
/// `occupations[k]` has length `N_bands` with values in `[0, 1]` (per spin
/// channel); `spin_factor` is `2.0` for spin-unpolarized, `1.0` for collinear.
pub fn projected_populations(
    k_weights: &[f64],
    occupations: &[&[f64]],
    projections: &[KProjection],
    spin_factor: f64,
) -> Result<(Vec<f64>, Vec<f64>), ResponseError> {
    if k_weights.is_empty()
        || k_weights.len() != occupations.len()
        || k_weights.len() != projections.len()
    {
        return Err(input("subspace: mismatched k-point counts for populations"));
    }
    if !spin_factor.is_finite() || spin_factor <= 0.0 {
        return Err(input("subspace: spin factor must be positive"));
    }
    let n_orb = projections[0].gauge.cols();
    let mut raw = vec![0.0_f64; n_orb];
    let mut lowdin = vec![0.0_f64; n_orb];
    for ((&wk, occ), proj) in k_weights.iter().zip(occupations).zip(projections) {
        if proj.gauge.cols() != n_orb {
            return Err(input(
                "subspace: inconsistent orbital count across k-points",
            ));
        }
        for (row, &b) in proj.window_bands.iter().enumerate() {
            let f = *occ
                .get(b)
                .ok_or_else(|| input("subspace: band index exceeds occupation slice"))?;
            let w = spin_factor * wk * f;
            for i in 0..n_orb {
                raw[i] += w * proj.overlap_raw[(row, i)].norm_sqr();
                lowdin[i] += w * proj.gauge[(row, i)].norm_sqr();
            }
        }
    }
    Ok((raw, lowdin))
}

/// One Wigner-Seitz lattice vector `R` of the `N_1 x N_2 x N_3` supercell and
/// its boundary degeneracy `g(R) >= 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WsPoint {
    pub r: [i32; 3],
    pub degeneracy: usize,
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

fn vec_from_int(a: [[f64; 3]; 3], r: [i32; 3]) -> [f64; 3] {
    let (r0, r1, r2) = (r[0] as f64, r[1] as f64, r[2] as f64);
    [
        r0 * a[0][0] + r1 * a[1][0] + r2 * a[2][0],
        r0 * a[0][1] + r1 * a[1][1] + r2 * a[2][1],
        r0 * a[0][2] + r1 * a[1][2] + r2 * a[2][2],
    ]
}

/// Exact Wigner-Seitz lattice vectors `R in Z^3` and degeneracies `g(R)` for
/// the supercell `(N_0 a_0, N_1 a_1, N_2 a_2)`, where `lattice_vectors_bohr[i]`
/// is the `i`-th primitive lattice vector `a_i` (Bohr).
///
/// Search bounds are derived from the longest supercell half-diagonal and the
/// dual (reciprocal) vector norms, so arbitrarily skewed cells are handled
/// without truncation. Verifies `sum_R 1/g(R) = N_0 N_1 N_2`.
pub fn wigner_seitz_points(
    lattice_vectors_bohr: [[f64; 3]; 3],
    mesh: [usize; 3],
) -> Result<Vec<WsPoint>, ResponseError> {
    if mesh.contains(&0) {
        return Err(input("subspace: k-mesh dimensions must be positive"));
    }
    for v in &lattice_vectors_bohr {
        if v.iter().any(|x| !x.is_finite()) {
            return Err(input("subspace: non-finite lattice vector"));
        }
    }
    let a = lattice_vectors_bohr;
    let vol = dot(a[0], cross(a[1], a[2])).abs();
    if !vol.is_finite() || vol <= 1e-12 {
        return Err(input("subspace: degenerate lattice vectors"));
    }
    // Dual vectors b_i / (2 pi) satisfy (b_i / 2pi) . a_j = delta_ij.
    let signed_vol = dot(a[0], cross(a[1], a[2]));
    let dual = [
        cross(a[1], a[2]).map(|x| x / signed_vol),
        cross(a[2], a[0]).map(|x| x / signed_vol),
        cross(a[0], a[1]).map(|x| x / signed_vol),
    ];
    let sc = [
        a[0].map(|x| x * mesh[0] as f64),
        a[1].map(|x| x * mesh[1] as f64),
        a[2].map(|x| x * mesh[2] as f64),
    ];
    // Longest half-diagonal of the supercell parallelepiped bounds |r| for any
    // point in the Wigner-Seitz cell.
    let mut r_max = 0.0_f64;
    for s0 in [-1.0_f64, 1.0] {
        for s1 in [-1.0_f64, 1.0] {
            for s2 in [-1.0_f64, 1.0] {
                let diag = [
                    0.5 * (s0 * sc[0][0] + s1 * sc[1][0] + s2 * sc[2][0]),
                    0.5 * (s0 * sc[0][1] + s1 * sc[1][1] + s2 * sc[2][1]),
                    0.5 * (s0 * sc[0][2] + s1 * sc[1][2] + s2 * sc[2][2]),
                ];
                r_max = r_max.max(norm(diag));
            }
        }
    }
    // Integer search bounds for R (|R_i| <= r_max |dual_i| + 1) and supercell
    // shifts T = (t_0 N_0, t_1 N_1, t_2 N_2) (|t_i| <= 2 r_max |dual_i| / N_i + 1).
    let mut r_bound = [0_i32; 3];
    let mut t_bound = [0_i32; 3];
    for i in 0..3 {
        let d_norm = norm(dual[i]);
        r_bound[i] = (r_max * d_norm).ceil() as i32 + 1;
        t_bound[i] = ((2.0 * r_max * d_norm) / (mesh[i] as f64)).ceil() as i32 + 1;
    }

    let n = [mesh[0] as i32, mesh[1] as i32, mesh[2] as i32];
    let mut shifts: Vec<[i32; 3]> = Vec::new();
    for t0 in -t_bound[0]..=t_bound[0] {
        for t1 in -t_bound[1]..=t_bound[1] {
            for t2 in -t_bound[2]..=t_bound[2] {
                shifts.push([t0 * n[0], t1 * n[1], t2 * n[2]]);
            }
        }
    }

    let mut points = Vec::new();
    for r0 in -r_bound[0]..=r_bound[0] {
        for r1 in -r_bound[1]..=r_bound[1] {
            for r2 in -r_bound[2]..=r_bound[2] {
                let r = [r0, r1, r2];
                let d0 = {
                    let v = vec_from_int(a, r);
                    dot(v, v)
                };
                if d0 > (r_max + 1e-8).powi(2) {
                    continue;
                }
                let tol = 1e-10 * d0.max(1.0);
                let mut min_d = f64::INFINITY;
                let mut count = 0_usize;
                for &t in &shifts {
                    let diff = [r[0] - t[0], r[1] - t[1], r[2] - t[2]];
                    let v = vec_from_int(a, diff);
                    let d = dot(v, v);
                    if d + tol < min_d {
                        min_d = d;
                        count = 1;
                    } else if (d - min_d).abs() <= tol {
                        count += 1;
                    }
                }
                if (d0 - min_d).abs() <= tol {
                    points.push(WsPoint {
                        r,
                        degeneracy: count,
                    });
                }
            }
        }
    }

    let sum_inv_g: f64 = points.iter().map(|p| 1.0 / (p.degeneracy as f64)).sum();
    let expected = (mesh[0] * mesh[1] * mesh[2]) as f64;
    if (sum_inv_g - expected).abs() > 1e-10 * expected {
        return Err(numerical(format!(
            "Wigner-Seitz partition of unity failed: sum(1/g) = {sum_inv_g:.12}, expected {expected}"
        )));
    }
    Ok(points)
}

/// Real-space tight-binding Hamiltonian `H(R)` in the projected Wannier basis
/// on the Wigner-Seitz supercell of a Gamma-centered uniform k-mesh (Hartree).
#[derive(Clone, Debug)]
pub struct RealSpaceHamiltonian {
    pub num_wann: usize,
    pub mesh: [usize; 3],
    pub points: Vec<WsPoint>,
    /// `hoppings[p]` corresponds to `points[p]`, each `num_wann x num_wann` (Ha).
    pub hoppings: Vec<ComplexMatrix>,
}

/// Fourier transform `H^(W)(k)` from a full Gamma-centered uniform k-mesh into
/// the Wigner-Seitz real-space representation `H(R)`.
pub fn build_real_space_hamiltonian(
    lattice_vectors_bohr: [[f64; 3]; 3],
    mesh: [usize; 3],
    k_fractional: &[[f64; 3]],
    hamiltonians_k: &[ComplexMatrix],
) -> Result<RealSpaceHamiltonian, ResponseError> {
    let nk = mesh[0]
        .checked_mul(mesh[1])
        .and_then(|v| v.checked_mul(mesh[2]))
        .ok_or_else(|| input("subspace: k-mesh overflow"))?;
    if nk == 0 || k_fractional.len() != nk || hamiltonians_k.len() != nk {
        return Err(input(format!(
            "subspace: expected {nk} k-points for mesh {:?}, got {} coords and {} Hamiltonians",
            mesh,
            k_fractional.len(),
            hamiltonians_k.len()
        )));
    }
    let num_wann = hamiltonians_k[0].rows();
    if num_wann == 0 {
        return Err(input("subspace: empty Wannier Hamiltonian"));
    }
    for h in hamiltonians_k {
        if h.rows() != num_wann || h.cols() != num_wann {
            return Err(input(
                "subspace: inconsistent Wannier Hamiltonian dimensions",
            ));
        }
    }

    let points = wigner_seitz_points(lattice_vectors_bohr, mesh)?;
    let inv_nk = 1.0 / (nk as f64);
    let mut hoppings = Vec::with_capacity(points.len());
    for pt in &points {
        let mut h_r = ComplexMatrix::zeros(num_wann, num_wann).map_err(numerical)?;
        for (kf, hk) in k_fractional.iter().zip(hamiltonians_k) {
            let phase_arg =
                -TAU * (kf[0] * pt.r[0] as f64 + kf[1] * pt.r[1] as f64 + kf[2] * pt.r[2] as f64);
            let factor = Complex64::from_polar(inv_nk, phase_arg);
            for j in 0..num_wann {
                for i in 0..num_wann {
                    h_r[(i, j)] += hk[(i, j)] * factor;
                }
            }
        }
        hoppings.push(h_r);
    }

    Ok(RealSpaceHamiltonian {
        num_wann,
        mesh,
        points,
        hoppings,
    })
}

impl RealSpaceHamiltonian {
    /// Wannier-interpolated Hamiltonian `H^(W)(k)` (Ha, Hermitized) at an
    /// arbitrary fractional wavevector `k_fractional`.
    pub fn interpolate_matrix(
        &self,
        k_fractional: [f64; 3],
    ) -> Result<ComplexMatrix, ResponseError> {
        if k_fractional.iter().any(|x| !x.is_finite()) {
            return Err(input("subspace: non-finite k-point for interpolation"));
        }
        let n = self.num_wann;
        let mut h_k = ComplexMatrix::zeros(n, n).map_err(numerical)?;
        for (pt, h_r) in self.points.iter().zip(&self.hoppings) {
            let phase_arg = TAU
                * (k_fractional[0] * pt.r[0] as f64
                    + k_fractional[1] * pt.r[1] as f64
                    + k_fractional[2] * pt.r[2] as f64);
            let weight = Complex64::from_polar(1.0 / (pt.degeneracy as f64), phase_arg);
            for j in 0..n {
                for i in 0..n {
                    h_k[(i, j)] += h_r[(i, j)] * weight;
                }
            }
        }
        hermitize_in_place(&mut h_k);
        Ok(h_k)
    }

    /// Wannier-interpolated eigenvalues (Ha, ascending) at `k_fractional`.
    pub fn interpolate_eigenvalues(
        &self,
        k_fractional: [f64; 3],
    ) -> Result<Vec<f64>, ResponseError> {
        let h_k = self.interpolate_matrix(k_fractional)?;
        let (evals, _) = hermitian_eigh(&h_k).map_err(numerical)?;
        Ok(evals)
    }

    /// Maximum Hermiticity symmetry defect `max_{R,i,j} |H_ij(R) - H_ji^*(-R)|` (Ha).
    pub fn hermiticity_defect(&self) -> f64 {
        let index: BTreeMap<[i32; 3], usize> = self
            .points
            .iter()
            .enumerate()
            .map(|(idx, p)| (p.r, idx))
            .collect();
        let n = self.num_wann;
        let mut defect = 0.0_f64;
        for (idx, pt) in self.points.iter().enumerate() {
            let neg = [-pt.r[0], -pt.r[1], -pt.r[2]];
            let Some(&neg_idx) = index.get(&neg) else {
                return f64::INFINITY;
            };
            let h_pos = &self.hoppings[idx];
            let h_neg = &self.hoppings[neg_idx];
            for j in 0..n {
                for i in 0..n {
                    defect = defect.max((h_pos[(i, j)] - h_neg[(j, i)].conj()).norm());
                }
            }
        }
        defect
    }
}

// ---------------------------------------------------------------------------
// R4A-PROJECTORS slice 1 (docs/roadmap/crpa-r4-design.md sections 3 and 7):
// the typed cRPA handoff `CorrelatedSubspace`, built by both the atomic-
// projection (Loewdin) and the imported Wannier90 paths.
// ---------------------------------------------------------------------------

/// Orthonormality gate `max |U^H U - I|` of a Loewdin gauge (design section 3).
pub const LOEWDIN_ORTHONORMALITY_TOLERANCE: f64 = 1e-12;
/// Orthonormality gate `max |U^H U - I|` of an imported (Wannier90) gauge.
pub const IMPORTED_ORTHONORMALITY_TOLERANCE: f64 = 1e-8;
/// Weight sum rule gate `|sum_m p_mk - N_orb|` of a Loewdin gauge. An imported
/// gauge adds `N_orb` times its orthonormality gate (the sum equals
/// `Tr(U^H U)`, which differs from `N_orb` by at most that defect per entry).
pub const WEIGHT_SUM_TOLERANCE: f64 = 1e-12;
/// Tolerance of the mesh and basis Bloch-vector checks (fractional units).
pub const MESH_TOLERANCE: f64 = 1e-10;

/// Origin of a subspace gauge; selects the orthonormality gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GaugeKind {
    /// Atomic projection with Loewdin orthonormalization (`U = A S^-1/2`).
    Loewdin,
    /// Gauge imported from Wannier90 `_u.mat` / `_u_dis.mat`.
    Imported,
}
impl GaugeKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Loewdin => "lowdin",
            Self::Imported => "wannier90",
        }
    }
    pub fn orthonormality_tolerance(self) -> f64 {
        match self {
            Self::Loewdin => LOEWDIN_ORTHONORMALITY_TOLERANCE,
            Self::Imported => IMPORTED_ORTHONORMALITY_TOLERANCE,
        }
    }
}

/// Energy reference of the band window (`reference_kind` in the records).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReferenceKind {
    /// Insulator: valence-band maximum over the mesh and channels.
    ValenceMaximum,
    /// Fermi-Dirac ground state: Fermi level re-solved on the NSCF mesh.
    FermiLevel,
}
impl ReferenceKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::ValenceMaximum => "vbm",
            Self::FermiLevel => "fermi",
        }
    }
}

/// One row of the orbital table: a label, the atom it sits on, `(l, m)` for a
/// pure real harmonic (`None` for hybrids such as `sp3` and for Wannier90
/// functions, which are labelled `"wannier i"`), and the site (Bohr).
#[derive(Clone, Debug, PartialEq)]
pub struct OrbitalLabel {
    pub label: String,
    pub atom: Option<usize>,
    pub l: Option<usize>,
    pub m: Option<isize>,
    pub site_bohr: Option<[f64; 3]>,
}

/// One spin channel of a [`CorrelatedSubspace`]: per mesh k the window band
/// indices `W_s(k)`, the semi-unitary gauge `U_s(k)` (`|W_s(k)| x N_orb`), the
/// weights `p_s,mk` over ALL solved bands (zero outside the window), the
/// occupations used (fraction in `[0, 1]` per band, without the spin factor)
/// and the function centers (Cartesian Bohr).
#[derive(Clone, Debug)]
pub struct ChannelGauge {
    pub windows: Vec<Vec<usize>>,
    pub gauges: Vec<ComplexMatrix>,
    pub weights: Vec<Vec<f64>>,
    pub occupations: Vec<Vec<f64>>,
    pub centers_bohr: Vec<[f64; 3]>,
}

/// Unchecked parts of a [`CorrelatedSubspace`]; [`CorrelatedSubspace::new`]
/// validates every contract before the handoff exists.
#[derive(Clone, Debug)]
pub struct CorrelatedSubspaceParts {
    /// Gamma-centred mesh `N1 x N2 x N3`.
    pub mesh: [usize; 3],
    /// Mesh coordinates in `[0, 1)^3`, order `(i0 * N1 + i1) * N2 + i2`.
    pub k_mesh_fractional: Vec<[f64; 3]>,
    /// Bloch vector of the coefficients (wrapped to `[-1/2, 1/2)^3`).
    pub k_basis_fractional: Vec<[f64; 3]>,
    /// Solved bands per k (length of every weight and occupation row).
    pub bands: usize,
    pub gauge_kind: GaugeKind,
    pub reference_kind: ReferenceKind,
    /// Window reference energy (Ha): VBM or Fermi level.
    pub reference_energy_ha: f64,
    pub orbitals: Vec<OrbitalLabel>,
    /// One (spin-unpolarized, spin factor 2) or two (collinear up, down;
    /// spin factor 1) channels.
    pub channels: Vec<ChannelGauge>,
    /// Caller-supplied fingerprint (the CLI's `projector_fingerprint`).
    pub fingerprint: String,
}

/// The validated localized subspace consumed by cRPA (design sections 3, 7):
/// one type for every method. Invariants established by [`Self::new`]:
/// `U^H U = I` (1e-12 Loewdin, 1e-8 imported), `p_mk = sum_i |U_mi|^2` in
/// `[0, 1]`, zero outside the window, `sum_m p_mk = N_orb` (1e-12, plus
/// `N_orb` times the orthonormality gate for imported gauges), the full
/// Gamma-centred mesh in canonical order and basis Bloch vectors that are the
/// mesh points wrapped to `[-1/2, 1/2)^3` (periodic gauge `U(k + G0) = U(k)`:
/// one gauge per mesh point, applied to the state relabelled by `G0`).
#[derive(Clone, Debug)]
pub struct CorrelatedSubspace {
    parts: CorrelatedSubspaceParts,
    max_orthonormality_defect: f64,
    max_weight_sum_defect: f64,
}

/// `max_{ij} |(U^H U - I)_ij|`.
pub fn orthonormality_defect(gauge: &ComplexMatrix) -> Result<f64, ResponseError> {
    let gram = gemm(gauge, MatrixOp::Adjoint, gauge, MatrixOp::Identity).map_err(numerical)?;
    let n = gauge.cols();
    let mut defect = 0.0_f64;
    for j in 0..n {
        for i in 0..n {
            let target = if i == j { 1.0 } else { 0.0 };
            defect = defect.max((gram[(i, j)] - Complex64::new(target, 0.0)).norm());
        }
    }
    if !defect.is_finite() {
        return Err(numerical("subspace: non-finite gauge"));
    }
    Ok(defect)
}

/// Weights `p_m = sum_i |U_mi|^2` over all `bands` (zero outside `window`).
pub fn subspace_weights(
    window: &[usize],
    gauge: &ComplexMatrix,
    bands: usize,
) -> Result<Vec<f64>, ResponseError> {
    if gauge.rows() != window.len() {
        return Err(input("subspace: gauge rows do not match the window"));
    }
    let mut out = vec![0.0_f64; bands];
    for (row, &b) in window.iter().enumerate() {
        let slot = out
            .get_mut(b)
            .ok_or_else(|| input("subspace: window band beyond the band count"))?;
        let mut w = 0.0;
        for i in 0..gauge.cols() {
            w += gauge[(row, i)].norm_sqr();
        }
        *slot = w;
    }
    Ok(out)
}

/// The gauge on ALL bands (`bands x N_orb`, zero rows outside `window`), the
/// layout of `wannier::evaluate_spreads` and `wfgrid`.
pub fn embed_gauge(
    window: &[usize],
    gauge: &ComplexMatrix,
    bands: usize,
) -> Result<ComplexMatrix, ResponseError> {
    if gauge.rows() != window.len() {
        return Err(input("subspace: gauge rows do not match the window"));
    }
    let mut out = ComplexMatrix::zeros(bands, gauge.cols()).map_err(numerical)?;
    for (row, &b) in window.iter().enumerate() {
        if b >= bands {
            return Err(input("subspace: window band beyond the band count"));
        }
        for i in 0..gauge.cols() {
            out[(b, i)] = gauge[(row, i)];
        }
    }
    Ok(out)
}

fn near_integer(x: f64) -> bool {
    (x - x.round()).abs() <= MESH_TOLERANCE
}

impl CorrelatedSubspace {
    /// Validate `parts` (see the type documentation) and build the handoff.
    pub fn new(parts: CorrelatedSubspaceParts) -> Result<Self, ResponseError> {
        let mesh = parts.mesh;
        if mesh.contains(&0) {
            return Err(input("subspace handoff: mesh entries must be positive"));
        }
        let nk = mesh[0] * mesh[1] * mesh[2];
        if parts.k_mesh_fractional.len() != nk || parts.k_basis_fractional.len() != nk {
            return Err(input(format!(
                "subspace handoff: mesh {mesh:?} needs {nk} k points, got {} mesh and {} basis",
                parts.k_mesh_fractional.len(),
                parts.k_basis_fractional.len()
            )));
        }
        for k in 0..nk {
            let idx = [
                k / (mesh[1] * mesh[2]),
                (k / mesh[2]) % mesh[1],
                k % mesh[2],
            ];
            let got = parts.k_mesh_fractional[k];
            let basis = parts.k_basis_fractional[k];
            for a in 0..3 {
                let expected = idx[a] as f64 / mesh[a] as f64;
                if (got[a] - expected).abs() > MESH_TOLERANCE {
                    return Err(input(format!(
                        "subspace handoff: k {k} is {got:?}, not the Gamma-centred mesh point (canonical order)"
                    )));
                }
                if !near_integer(basis[a] - got[a])
                    || basis[a] < -0.5 - MESH_TOLERANCE
                    || basis[a] >= 0.5 + MESH_TOLERANCE
                {
                    return Err(input(format!(
                        "subspace handoff: basis Bloch vector {basis:?} of k {k} is not the mesh point wrapped to [-1/2, 1/2)"
                    )));
                }
            }
        }
        let n_orb = parts.orbitals.len();
        if n_orb == 0 || parts.bands < n_orb {
            return Err(input("subspace handoff: need 1 <= N_orb <= bands orbitals"));
        }
        if !(1..=2).contains(&parts.channels.len()) {
            return Err(input("subspace handoff: one or two spin channels"));
        }
        if !parts.reference_energy_ha.is_finite() || parts.fingerprint.is_empty() {
            return Err(input(
                "subspace handoff: finite reference energy and a fingerprint are required",
            ));
        }
        let orth_tol = parts.gauge_kind.orthonormality_tolerance();
        let sum_tol = WEIGHT_SUM_TOLERANCE
            + match parts.gauge_kind {
                GaugeKind::Loewdin => 0.0,
                GaugeKind::Imported => n_orb as f64 * IMPORTED_ORTHONORMALITY_TOLERANCE,
            };
        let mut max_orth = 0.0_f64;
        let mut max_sum = 0.0_f64;
        for (s, ch) in parts.channels.iter().enumerate() {
            if ch.windows.len() != nk
                || ch.gauges.len() != nk
                || ch.weights.len() != nk
                || ch.occupations.len() != nk
                || ch.centers_bohr.len() != n_orb
            {
                return Err(input(format!(
                    "subspace handoff: channel {s} needs {nk} windows, gauges, weights, occupations and {n_orb} centers"
                )));
            }
            if ch.centers_bohr.iter().flatten().any(|x| !x.is_finite()) {
                return Err(input("subspace handoff: non-finite center"));
            }
            for k in 0..nk {
                let w = &ch.windows[k];
                let u = &ch.gauges[k];
                if w.len() < n_orb || w.windows(2).any(|p| p[0] >= p[1]) {
                    return Err(input(format!(
                        "subspace handoff: channel {s} k {k}: window of {} bands (strictly ascending, at least {n_orb})",
                        w.len()
                    )));
                }
                if u.rows() != w.len() || u.cols() != n_orb {
                    return Err(input(format!(
                        "subspace handoff: channel {s} k {k}: gauge {}x{}, expected {}x{n_orb}",
                        u.rows(),
                        u.cols(),
                        w.len()
                    )));
                }
                let defect = orthonormality_defect(u)?;
                if defect > orth_tol {
                    return Err(numerical(format!(
                        "subspace handoff: channel {s} k {k}: max |U^H U - I| = {defect:.3e} > {orth_tol:.0e} ({})",
                        parts.gauge_kind.name()
                    )));
                }
                max_orth = max_orth.max(defect);
                let recomputed = subspace_weights(w, u, parts.bands)?;
                let p = &ch.weights[k];
                let f = &ch.occupations[k];
                if p.len() != parts.bands || f.len() != parts.bands {
                    return Err(input(format!(
                        "subspace handoff: channel {s} k {k}: weight and occupation rows need {} bands",
                        parts.bands
                    )));
                }
                for b in 0..parts.bands {
                    // Same arithmetic as `subspace_weights`: bit-equal unless
                    // the caller changed the rows after building them.
                    if (p[b] - recomputed[b]).abs() > 1e-14
                        || !(-1e-12..=1.0 + 1e-12).contains(&p[b])
                    {
                        return Err(numerical(format!(
                            "subspace handoff: channel {s} k {k} band {b}: weight {} is not sum_i |U_bi|^2 = {} in [0, 1]",
                            p[b], recomputed[b]
                        )));
                    }
                    if !(0.0..=1.0).contains(&f[b]) {
                        return Err(input(format!(
                            "subspace handoff: channel {s} k {k} band {b}: occupation {} outside [0, 1]",
                            f[b]
                        )));
                    }
                }
                let sum: f64 = p.iter().sum();
                let defect = (sum - n_orb as f64).abs();
                if defect.is_nan() || defect > sum_tol {
                    return Err(numerical(format!(
                        "subspace handoff: channel {s} k {k}: sum_m p_mk = {sum}, expected {n_orb} within {sum_tol:.1e}"
                    )));
                }
                max_sum = max_sum.max(defect);
            }
        }
        Ok(Self {
            parts,
            max_orthonormality_defect: max_orth,
            max_weight_sum_defect: max_sum,
        })
    }
    pub fn mesh(&self) -> [usize; 3] {
        self.parts.mesh
    }
    pub fn nk(&self) -> usize {
        self.parts.k_mesh_fractional.len()
    }
    pub fn n_orb(&self) -> usize {
        self.parts.orbitals.len()
    }
    pub fn bands(&self) -> usize {
        self.parts.bands
    }
    pub fn k_mesh_fractional(&self) -> &[[f64; 3]] {
        &self.parts.k_mesh_fractional
    }
    pub fn k_basis_fractional(&self) -> &[[f64; 3]] {
        &self.parts.k_basis_fractional
    }
    pub fn gauge_kind(&self) -> GaugeKind {
        self.parts.gauge_kind
    }
    pub fn reference_kind(&self) -> ReferenceKind {
        self.parts.reference_kind
    }
    pub fn reference_energy_ha(&self) -> f64 {
        self.parts.reference_energy_ha
    }
    /// 2 for one (spin-unpolarized) channel, 1 for two collinear channels.
    pub fn spin_factor(&self) -> f64 {
        if self.parts.channels.len() == 1 {
            2.0
        } else {
            1.0
        }
    }
    pub fn orbitals(&self) -> &[OrbitalLabel] {
        &self.parts.orbitals
    }
    pub fn channels(&self) -> &[ChannelGauge] {
        &self.parts.channels
    }
    pub fn fingerprint(&self) -> &str {
        &self.parts.fingerprint
    }
    pub fn max_orthonormality_defect(&self) -> f64 {
        self.max_orthonormality_defect
    }
    pub fn max_weight_sum_defect(&self) -> f64 {
        self.max_weight_sum_defect
    }
    /// `U_s(k)` on all bands (`bands x N_orb`, zero rows outside the window).
    pub fn full_gauge(&self, channel: usize, k: usize) -> Result<ComplexMatrix, ResponseError> {
        let ch = self
            .parts
            .channels
            .get(channel)
            .ok_or_else(|| input("subspace handoff: channel index"))?;
        let w = ch
            .windows
            .get(k)
            .ok_or_else(|| input("subspace handoff: k index"))?;
        embed_gauge(w, &ch.gauges[k], self.parts.bands)
    }
    /// Orbital populations of a channel: `spin_factor (1/N_k) sum_k sum_m
    /// f_mk |U_mi(k)|^2` (equal weights of the full mesh).
    pub fn populations(&self, channel: usize) -> Result<Vec<f64>, ResponseError> {
        let ch = self
            .parts
            .channels
            .get(channel)
            .ok_or_else(|| input("subspace handoff: channel index"))?;
        let n_orb = self.n_orb();
        let scale = self.spin_factor() / self.nk() as f64;
        let mut out = vec![0.0_f64; n_orb];
        for k in 0..self.nk() {
            for (row, &b) in ch.windows[k].iter().enumerate() {
                let f = ch.occupations[k][b];
                for (i, o) in out.iter_mut().enumerate() {
                    *o += scale * f * ch.gauges[k][(row, i)].norm_sqr();
                }
            }
        }
        Ok(out)
    }
}

fn is_matrix_finite(m: &ComplexMatrix) -> bool {
    for j in 0..m.cols() {
        for z in m.column(j) {
            if !z.re.is_finite() || !z.im.is_finite() {
                return false;
            }
        }
    }
    true
}

fn build_subspace_q(
    n_win: usize,
    frozen_pos: &[usize],
    free_pos: &[usize],
    v_rem: Option<&ComplexMatrix>,
) -> Result<ComplexMatrix, ResponseError> {
    let n_froz = frozen_pos.len();
    let n_rem = v_rem.map_or(0, ComplexMatrix::cols);
    let mut q = ComplexMatrix::zeros(n_win, n_froz + n_rem).map_err(numerical)?;
    for (col, &row) in frozen_pos.iter().enumerate() {
        q[(row, col)] = Complex64::new(1.0, 0.0);
    }
    if let Some(v) = v_rem {
        for col in 0..n_rem {
            for (r_idx, &row) in free_pos.iter().enumerate() {
                q[(row, n_froz + col)] = v[(r_idx, col)];
            }
        }
    }
    Ok(q)
}

fn top_eigenvectors(h: &ComplexMatrix, count: usize) -> Result<ComplexMatrix, ResponseError> {
    let n = h.rows();
    debug_assert_eq!(n, h.cols());
    debug_assert!(count <= n);
    let (_, evecs) = hermitian_eigh(h).map_err(numerical)?;
    let mut out = ComplexMatrix::zeros(n, count).map_err(numerical)?;
    let start = n - count;
    for col in 0..count {
        out.column_mut(col)
            .copy_from_slice(evecs.column(start + col));
    }
    Ok(out)
}

fn compute_omega_i(
    q: &[ComplexMatrix],
    bset: &BVectorSet,
    neighbors: &[Vec<KNeighbor>],
    m_win: &[Vec<ComplexMatrix>],
    n_orb: usize,
) -> Result<f64, ResponseError> {
    let inv_nk = 1.0 / (q.len() as f64);
    let mut omega_i = 0.0_f64;
    for k in 0..q.len() {
        for (ib, bv) in bset.vectors.iter().enumerate() {
            let kn = neighbors[k][ib].neighbor_k_index;
            let mq = gemm(
                &m_win[k][ib],
                MatrixOp::Identity,
                &q[kn],
                MatrixOp::Identity,
            )
            .map_err(numerical)?;
            let m_sub =
                gemm(&q[k], MatrixOp::Adjoint, &mq, MatrixOp::Identity).map_err(numerical)?;
            let mut frob2 = 0.0_f64;
            for j in 0..n_orb {
                for i in 0..n_orb {
                    frob2 += m_sub[(i, j)].norm_sqr();
                }
            }
            omega_i += inv_nk * bv.weight * ((n_orb as f64) - frob2);
        }
    }
    if !omega_i.is_finite() {
        return Err(numerical("disentangle: non-finite Omega_I"));
    }
    Ok(omega_i)
}

/// Souza-Marzari-Vanderbilt (PRB 65, 035109) inner frozen-window disentanglement
/// followed by smooth Loewdin orthonormalization inside the converged subspace.
///
/// Every band in `frozen_bands[k]` is preserved identically in the subspace
/// `Q_k` (`p_m = 1.0` and exact DFT eigenvalue recovery in `H^(W)(k)`). The
/// remaining `N_orb - N_froz(k)` free-sector degrees of freedom are initialized
/// from `A_free A_free^H` and iteratively rotated to minimize the gauge-invariant
/// spread `Omega_I`.
#[allow(clippy::too_many_arguments)]
pub fn disentangle_frozen_window(
    window_bands: &[Vec<usize>],
    frozen_bands: &[Vec<usize>],
    raw_overlaps: &[ComplexMatrix],
    eigenvalues: &[Vec<f64>],
    bset: &BVectorSet,
    neighbors: &[Vec<KNeighbor>],
    mmn: &[Vec<ComplexMatrix>],
    options: DisentangleOptions,
) -> Result<(Vec<KProjection>, DisentangleReport), ResponseError> {
    if options.max_iter == 0 {
        return Err(input("disentangle: max_iter must be positive"));
    }
    if !options.mix.is_finite() || options.mix <= 0.0 || options.mix > 1.0 {
        return Err(input("disentangle: mix must be finite and in (0, 1]"));
    }
    if !options.conv_tol.is_finite() || options.conv_tol <= 0.0 {
        return Err(input("disentangle: conv_tol must be finite and positive"));
    }
    if !options.singular_tol.is_finite() || options.singular_tol <= 0.0 {
        return Err(input(
            "disentangle: singular_tol must be finite and positive",
        ));
    }

    let nk = window_bands.len();
    if nk == 0
        || frozen_bands.len() != nk
        || raw_overlaps.len() != nk
        || eigenvalues.len() != nk
        || neighbors.len() != nk
        || mmn.len() != nk
    {
        return Err(input(
            "disentangle: mismatched or empty k-point slices across inputs",
        ));
    }
    let nb = bset.vectors.len();
    if nb == 0 {
        return Err(input("disentangle: empty b-vector shell set"));
    }
    if bset.vectors.iter().any(|bv| !bv.weight.is_finite()) {
        return Err(input("disentangle: non-finite b-vector weight"));
    }
    let n_orb = raw_overlaps[0].cols();
    if n_orb == 0 {
        return Err(input("disentangle: empty trial orbital set"));
    }

    // Fail-closed validation and partition of each k-point's outer window into
    // frozen and free positions.
    let mut frozen_pos_all: Vec<Vec<usize>> = Vec::with_capacity(nk);
    let mut free_pos_all: Vec<Vec<usize>> = Vec::with_capacity(nk);
    for k in 0..nk {
        let evals = &eigenvalues[k];
        let n_bands = evals.len();
        if n_bands == 0 || evals.iter().any(|e| !e.is_finite()) {
            return Err(input(format!(
                "disentangle: k-point {k} has empty or non-finite eigenvalues"
            )));
        }
        let win = &window_bands[k];
        if win.len() < n_orb {
            return Err(input(format!(
                "disentangle: k-point {k} outer window has {} bands, fewer than {n_orb} trial orbitals",
                win.len()
            )));
        }
        for (idx, &b) in win.iter().enumerate() {
            if b >= n_bands {
                return Err(input(format!(
                    "disentangle: k-point {k} window band {b} out of range (n_bands = {n_bands})"
                )));
            }
            if idx > 0 && b <= win[idx - 1] {
                return Err(input(format!(
                    "disentangle: k-point {k} window bands must be strictly ascending"
                )));
            }
        }
        let ov = &raw_overlaps[k];
        if ov.rows() != win.len() || ov.cols() != n_orb {
            return Err(input(format!(
                "disentangle: k-point {k} overlap shape ({}x{}) does not match ({}x{n_orb})",
                ov.rows(),
                ov.cols(),
                win.len()
            )));
        }
        if !is_matrix_finite(ov) {
            return Err(input(format!(
                "disentangle: k-point {k} raw overlap matrix contains non-finite entries"
            )));
        }

        let froz = &frozen_bands[k];
        if froz.len() > n_orb {
            return Err(input(format!(
                "disentangle: k-point {k} frozen window has {} bands > {n_orb} trial orbitals; narrow frozen_window_ha or enrich the orbital basis",
                froz.len()
            )));
        }
        let mut froz_pos = Vec::with_capacity(froz.len());
        let mut is_frozen_row = vec![false; win.len()];
        for (idx, &b) in froz.iter().enumerate() {
            if idx > 0 && b <= froz[idx - 1] {
                return Err(input(format!(
                    "disentangle: k-point {k} frozen bands must be strictly ascending"
                )));
            }
            let pos = win.binary_search(&b).map_err(|_| {
                input(format!(
                    "disentangle: k-point {k} frozen band {b} is not contained in outer window"
                ))
            })?;
            is_frozen_row[pos] = true;
            froz_pos.push(pos);
        }
        let free_pos: Vec<usize> = (0..win.len()).filter(|&r| !is_frozen_row[r]).collect();
        frozen_pos_all.push(froz_pos);
        free_pos_all.push(free_pos);

        if neighbors[k].len() != nb || mmn[k].len() != nb {
            return Err(input(format!(
                "disentangle: k-point {k} neighbor/mmn count does not match {nb} b-vectors"
            )));
        }
        for ib in 0..nb {
            let kn = neighbors[k][ib].neighbor_k_index;
            if kn >= nk {
                return Err(input(format!(
                    "disentangle: k-point {k} neighbor index {kn} out of range (nk = {nk})"
                )));
            }
            let m = &mmn[k][ib];
            if m.rows() != n_bands || m.cols() != eigenvalues[kn].len() {
                return Err(input(format!(
                    "disentangle: k-point {k} b-vector {ib} mmn shape ({}x{}) does not match ({}x{})",
                    m.rows(),
                    m.cols(),
                    n_bands,
                    eigenvalues[kn].len()
                )));
            }
        }
    }

    // Pre-slice M(k, b) to outer windows and free sectors.
    let mut m_win: Vec<Vec<ComplexMatrix>> = Vec::with_capacity(nk);
    let mut m_free_win: Vec<Vec<ComplexMatrix>> = Vec::with_capacity(nk);
    for k in 0..nk {
        let win_k = &window_bands[k];
        let free_pos_k = &free_pos_all[k];
        let mut row_win = Vec::with_capacity(nb);
        let mut row_free = Vec::with_capacity(nb);
        for ib in 0..nb {
            let kn = neighbors[k][ib].neighbor_k_index;
            let win_kn = &window_bands[kn];
            let m_full = &mmn[k][ib];
            let mut mw = ComplexMatrix::zeros(win_k.len(), win_kn.len()).map_err(numerical)?;
            for (c, &bn) in win_kn.iter().enumerate() {
                for (r, &bm) in win_k.iter().enumerate() {
                    let z = m_full[(bm, bn)];
                    if !z.re.is_finite() || !z.im.is_finite() {
                        return Err(input(format!(
                            "disentangle: non-finite mmn entry at k={k}, b={ib}"
                        )));
                    }
                    mw[(r, c)] = z;
                }
            }
            let mut mf = ComplexMatrix::zeros(free_pos_k.len(), win_kn.len()).map_err(numerical)?;
            for c in 0..win_kn.len() {
                for (r_free, &r_win) in free_pos_k.iter().enumerate() {
                    mf[(r_free, c)] = mw[(r_win, c)];
                }
            }
            row_win.push(mw);
            row_free.push(mf);
        }
        m_win.push(row_win);
        m_free_win.push(row_free);
    }

    // Free-sector initialization: Q_k = [E_froz, E_free V_rem^(0)], where
    // V_rem^(0) are the top N_rem eigenvectors of A_free A_free^H.
    let mut q: Vec<ComplexMatrix> = Vec::with_capacity(nk);
    let mut has_free_dof = false;
    for k in 0..nk {
        let n_win = window_bands[k].len();
        let froz_pos = &frozen_pos_all[k];
        let free_pos = &free_pos_all[k];
        let n_rem = n_orb - froz_pos.len();
        let n_free = free_pos.len();
        let qk = if n_rem == 0 {
            build_subspace_q(n_win, froz_pos, free_pos, None)?
        } else if n_rem == n_free {
            let mut eye = ComplexMatrix::zeros(n_free, n_free).map_err(numerical)?;
            for i in 0..n_free {
                eye[(i, i)] = Complex64::new(1.0, 0.0);
            }
            build_subspace_q(n_win, froz_pos, free_pos, Some(&eye))?
        } else {
            has_free_dof = true;
            let ov = &raw_overlaps[k];
            let mut a_free = ComplexMatrix::zeros(n_free, n_orb).map_err(numerical)?;
            for col in 0..n_orb {
                for (r_free, &r_win) in free_pos.iter().enumerate() {
                    a_free[(r_free, col)] = ov[(r_win, col)];
                }
            }
            let mut g_free =
                gemm(&a_free, MatrixOp::Identity, &a_free, MatrixOp::Adjoint).map_err(numerical)?;
            hermitize_in_place(&mut g_free);
            let v_rem = top_eigenvectors(&g_free, n_rem)?;
            build_subspace_q(n_win, froz_pos, free_pos, Some(&v_rem))?
        };
        q.push(qk);
    }

    let initial_omega_i_bohr2 = compute_omega_i(&q, bset, neighbors, &m_win, n_orb)?;
    let mut best_omega_i = initial_omega_i_bohr2;
    let mut best_q = q.clone();
    let mut iterations = 0_usize;
    let mut converged = !has_free_dof;

    if has_free_dof {
        let mut z_prev: Vec<Option<ComplexMatrix>> = vec![None; nk];
        let mut prev_omega_i = initial_omega_i_bohr2;
        for iter in 1..=options.max_iter {
            let mut q_next = Vec::with_capacity(nk);
            for k in 0..nk {
                let froz_pos = &frozen_pos_all[k];
                let free_pos = &free_pos_all[k];
                let n_rem = n_orb - froz_pos.len();
                let n_free = free_pos.len();
                if n_rem == 0 || n_rem == n_free {
                    q_next.push(q[k].clone());
                    continue;
                }
                let mut z_k = ComplexMatrix::zeros(n_free, n_free).map_err(numerical)?;
                for (ib, bv) in bset.vectors.iter().enumerate() {
                    let kn = neighbors[k][ib].neighbor_k_index;
                    let m_free_s = gemm(
                        &m_free_win[k][ib],
                        MatrixOp::Identity,
                        &q[kn],
                        MatrixOp::Identity,
                    )
                    .map_err(numerical)?;
                    let term = gemm(&m_free_s, MatrixOp::Identity, &m_free_s, MatrixOp::Adjoint)
                        .map_err(numerical)?;
                    for j in 0..n_free {
                        for i in 0..n_free {
                            z_k[(i, j)] += term[(i, j)] * bv.weight;
                        }
                    }
                }
                hermitize_in_place(&mut z_k);

                let z_eff = if let Some(prev) = &z_prev[k] {
                    let mut mixed = ComplexMatrix::zeros(n_free, n_free).map_err(numerical)?;
                    let one_minus_mix = 1.0 - options.mix;
                    for j in 0..n_free {
                        for i in 0..n_free {
                            mixed[(i, j)] =
                                z_k[(i, j)] * options.mix + prev[(i, j)] * one_minus_mix;
                        }
                    }
                    hermitize_in_place(&mut mixed);
                    mixed
                } else {
                    z_k
                };
                let v_rem = top_eigenvectors(&z_eff, n_rem)?;
                z_prev[k] = Some(z_eff);
                q_next.push(build_subspace_q(
                    window_bands[k].len(),
                    froz_pos,
                    free_pos,
                    Some(&v_rem),
                )?);
            }
            q = q_next;
            let omega_i = compute_omega_i(&q, bset, neighbors, &m_win, n_orb)?;
            if omega_i < best_omega_i {
                best_omega_i = omega_i;
                best_q = q.clone();
            }
            iterations = iter;
            if (omega_i - prev_omega_i).abs() <= options.conv_tol {
                converged = true;
                break;
            }
            prev_omega_i = omega_i;
        }
    }

    // Smooth Loewdin gauge inside converged subspace Q_k and frozen-band diagnostics.
    let mut projections = Vec::with_capacity(nk);
    let mut max_frozen_eigenvalue_error_ha = 0.0_f64;
    let mut max_frozen_weight_defect = 0.0_f64;

    for k in 0..nk {
        let win = &window_bands[k];
        let evals = &eigenvalues[k];
        let n_win = win.len();
        let qk = &best_q[k];
        let a_k = &raw_overlaps[k];

        // A_tilde = Q_k^H A_k  (N_orb x N_orb)
        let a_tilde = gemm(qk, MatrixOp::Adjoint, a_k, MatrixOp::Identity).map_err(numerical)?;
        // S_tilde = A_tilde^H A_tilde  (N_orb x N_orb), explicitly Hermitized.
        let mut s_tilde =
            gemm(&a_tilde, MatrixOp::Adjoint, &a_tilde, MatrixOp::Identity).map_err(numerical)?;
        hermitize_in_place(&mut s_tilde);

        let trace_s: f64 = (0..n_orb).map(|i| s_tilde[(i, i)].re).sum();
        let spilling = 1.0 - trace_s / (n_orb as f64);

        let (overlap_eigenvalues, evecs) = hermitian_eigh(&s_tilde).map_err(numerical)?;
        let min_ev = overlap_eigenvalues[0];
        if !min_ev.is_finite() || min_ev <= options.singular_tol {
            return Err(numerical(format!(
                "disentangle at k-point {k}: projected overlap S_tilde = A_tilde^H A_tilde is rank-deficient (min eigenvalue {min_ev:.3e} <= {:.3e})",
                options.singular_tol
            )));
        }

        // S_tilde^{-1/2} = V diag(lambda^{-1/2}) V^H
        let mut v_scaled = ComplexMatrix::zeros(n_orb, n_orb).map_err(numerical)?;
        for j in 0..n_orb {
            let factor = overlap_eigenvalues[j].powf(-0.5);
            for i in 0..n_orb {
                v_scaled[(i, j)] = evecs[(i, j)] * factor;
            }
        }
        let inv_sqrt =
            gemm(&v_scaled, MatrixOp::Identity, &evecs, MatrixOp::Adjoint).map_err(numerical)?;

        // W_k = A_tilde S_tilde^{-1/2}, U_k = Q_k W_k  (N_win x N_orb)
        let w_k =
            gemm(&a_tilde, MatrixOp::Identity, &inv_sqrt, MatrixOp::Identity).map_err(numerical)?;
        let gauge = gemm(qk, MatrixOp::Identity, &w_k, MatrixOp::Identity).map_err(numerical)?;

        let orthonormality_defect = orthonormality_defect(&gauge)?;
        let band_weights = subspace_weights(win, &gauge, evals.len())?;

        // H^(W)(k) = U_k^H diag(eps_win) U_k
        let mut eu = ComplexMatrix::zeros(n_win, n_orb).map_err(numerical)?;
        for (row, &b) in win.iter().enumerate() {
            let e = evals[b];
            for j in 0..n_orb {
                eu[(row, j)] = gauge[(row, j)] * e;
            }
        }
        let mut hamiltonian_k =
            gemm(&gauge, MatrixOp::Adjoint, &eu, MatrixOp::Identity).map_err(numerical)?;
        let hermiticity_defect = hermitize_in_place(&mut hamiltonian_k);

        if !frozen_bands[k].is_empty() {
            let (h_evals, _) = hermitian_eigh(&hamiltonian_k).map_err(numerical)?;
            for &b in &frozen_bands[k] {
                let eps_dft = evals[b];
                let dist = h_evals
                    .iter()
                    .map(|&e| (e - eps_dft).abs())
                    .fold(f64::INFINITY, f64::min);
                max_frozen_eigenvalue_error_ha = max_frozen_eigenvalue_error_ha.max(dist);
                max_frozen_weight_defect =
                    max_frozen_weight_defect.max((band_weights[b] - 1.0).abs());
            }
        }

        projections.push(KProjection {
            window_bands: win.clone(),
            overlap_raw: a_k.clone(),
            gauge,
            overlap_eigenvalues,
            orthonormality_defect,
            spilling,
            band_weights,
            hamiltonian_k,
            hermiticity_defect,
        });
    }

    let report = DisentangleReport {
        initial_omega_i_bohr2,
        final_omega_i_bohr2: best_omega_i,
        iterations,
        converged,
        max_frozen_eigenvalue_error_ha,
        max_frozen_weight_defect,
    };
    Ok((projections, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wannier::{find_bvector_shells, mesh_neighbors};

    fn cubic_bset(
        a_bohr: f64,
        mesh: [usize; 3],
    ) -> ([[f64; 3]; 3], BVectorSet, Vec<Vec<KNeighbor>>) {
        let cell = [[a_bohr, 0.0, 0.0], [0.0, a_bohr, 0.0], [0.0, 0.0, a_bohr]];
        let b = TAU / a_bohr;
        let recip = [[b, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, b]];
        let bset = find_bvector_shells(recip, mesh).unwrap();
        let neighbors = mesh_neighbors(mesh, &bset);
        (cell, bset, neighbors)
    }

    #[test]
    fn al_like_rayleigh_mixing_counterexample_preserves_frozen_band() {
        // Al-like counterexample: band b3 has 0.86 overlap with orbital 3 and
        // band b7 at +10 eV has 0.14 overlap with orbital 3. One-shot Loewdin
        // mixes them and shifts b3 upward by 0.14 * 10 eV = +1.4 eV; SMV frozen
        // disentanglement preserves b3 to <= 1e-13 Ha with p_3 == 1.0.
        const HA_TO_EV: f64 = 27.211_386_245_988;
        let ten_ev_ha = 10.0 / HA_TO_EV;
        let n_bands = 8;
        let n_orb = 4;
        let eigenvalues = vec![-0.30, -0.20, -0.10, 0.00, 0.15, 0.25, 0.30, ten_ev_ha];
        let window: Vec<usize> = (0..n_bands).collect();
        let frozen = vec![0, 1, 3]; // N_froz = 3 < N_orb = 4 => N_rem = 1

        let mut bloch = ComplexMatrix::zeros(n_bands, n_bands).unwrap();
        for i in 0..n_bands {
            bloch[(i, i)] = Complex64::new(1.0, 0.0);
        }
        let mut trial = ComplexMatrix::zeros(n_bands, n_orb).unwrap();
        trial[(0, 0)] = Complex64::new(1.0, 0.0);
        trial[(1, 1)] = Complex64::new(1.0, 0.0);
        trial[(2, 2)] = Complex64::new(0.90_f64.sqrt(), 0.0);
        trial[(4, 2)] = Complex64::new(0.10_f64.sqrt(), 0.0);
        trial[(3, 3)] = Complex64::new(0.86_f64.sqrt(), 0.0);
        trial[(7, 3)] = Complex64::new(0.14_f64.sqrt(), 0.0);

        // 1. One-shot Loewdin exhibits the exact +1.4 eV Rayleigh shift on b3.
        let one_shot = project_k(
            &bloch,
            &eigenvalues,
            &trial,
            &window,
            DEFAULT_SINGULAR_TOLERANCE,
        )
        .unwrap();
        let (os_evals, _) = hermitian_eigh(&one_shot.hamiltonian_k).unwrap();
        let os_shift_ev = (one_shot.hamiltonian_k[(3, 3)].re - eigenvalues[3]) * HA_TO_EV;
        assert!(
            (os_shift_ev - 1.4).abs() < 1e-12,
            "expected +1.4 eV one-shot Rayleigh shift, got {os_shift_ev:.6} eV"
        );
        let os_nearest = os_evals
            .iter()
            .map(|&e| (e - eigenvalues[3]).abs())
            .fold(f64::INFINITY, f64::min);
        assert!(
            os_nearest * HA_TO_EV > 1.39,
            "one-shot eigenvalue closest to b3 should be shifted by ~1.4 eV, got {:.6} eV",
            os_nearest * HA_TO_EV
        );
        assert!((one_shot.band_weights[3] - 0.86).abs() < 1e-13);

        // 2. SMV frozen-window disentanglement eliminates the shift completely.
        let (_, bset, neighbors) = cubic_bset(5.0, [1, 1, 1]);
        let mmn = vec![vec![bloch.clone(); bset.vectors.len()]];
        let (projs, report) = disentangle_frozen_window(
            &[window],
            &[frozen],
            &[one_shot.overlap_raw],
            std::slice::from_ref(&eigenvalues),
            &bset,
            &neighbors,
            &mmn,
            DisentangleOptions::default(),
        )
        .unwrap();
        assert!(report.converged);
        assert!(
            report.max_frozen_eigenvalue_error_ha <= 1e-13,
            "max_frozen_eigenvalue_error_ha = {:.3e}",
            report.max_frozen_eigenvalue_error_ha
        );
        assert!(
            report.max_frozen_weight_defect <= 1e-13,
            "max_frozen_weight_defect = {:.3e}",
            report.max_frozen_weight_defect
        );
        let proj = &projs[0];
        assert!(proj.orthonormality_defect <= 1e-13);
        assert!((proj.band_weights[3] - 1.0).abs() <= 1e-13);
        assert!(proj.band_weights[7].abs() <= 1e-13);
        let (dis_evals, _) = hermitian_eigh(&proj.hamiltonian_k).unwrap();
        let dis_nearest = dis_evals
            .iter()
            .map(|&e| (e - eigenvalues[3]).abs())
            .fold(f64::INFINITY, f64::min);
        assert!(
            dis_nearest <= 1e-13,
            "frozen b3 eigenvalue error = {dis_nearest:.3e} Ha"
        );
    }

    #[test]
    fn multi_k_smv_decreases_omega_i_and_preserves_off_grid_interpolation() {
        // 4x4x4 isotropic cubic mesh (all 6 nearest-neighbor b-vectors carry equal
        // positive weight w_b), N_bands = 4, N_orb = 2, band 0 frozen (N_froz = 1, N_rem = 1).
        // True smooth subspace is span{e_0, e_1} in C^6 (Omega_I = 0) with a band crossing
        // where e_1 moves from band index 1 (k_x < 0.4) to band index 2 (k_x >= 0.4).
        // Intruders rotate into e_4/e_5 along k_x so they have zero x-neighbor overlap.
        let mesh = [4, 4, 4];
        let (cell, bset, neighbors) = cubic_bset(5.0, mesh);
        let nk = mesh[0] * mesh[1] * mesh[2];
        let mut k_fracs = Vec::with_capacity(nk);
        for i0 in 0..mesh[0] {
            for i1 in 0..mesh[1] {
                for i2 in 0..mesh[2] {
                    k_fracs.push([
                        i0 as f64 / mesh[0] as f64,
                        i1 as f64 / mesh[1] as f64,
                        i2 as f64 / mesh[2] as f64,
                    ]);
                }
            }
        }

        let eps0_fn = |k: [f64; 3]| -0.50 - 0.12 * (TAU * k[0]).cos();
        let eps1_fn = |k: [f64; 3]| 0.10 + 0.08 * (TAU * k[0]).cos();

        // Trial orbitals in C^6: 45-degree hybrids of e_0, e_1 contaminated by intruders.
        let mut g_trial = ComplexMatrix::zeros(6, 2).unwrap();
        let s2 = 0.5_f64.sqrt();
        g_trial[(0, 0)] = Complex64::new(s2, 0.0);
        g_trial[(1, 0)] = Complex64::new(s2, 0.0);
        g_trial[(2, 0)] = Complex64::new(0.5, 0.0);
        g_trial[(4, 0)] = Complex64::new(0.5, 0.0);
        g_trial[(0, 1)] = Complex64::new(s2, 0.0);
        g_trial[(1, 1)] = Complex64::new(-s2, 0.0);
        g_trial[(3, 1)] = Complex64::new(0.5, 0.0);
        g_trial[(5, 1)] = Complex64::new(0.5, 0.0);
        for col in 0..2 {
            let nrm = g_trial
                .column(col)
                .iter()
                .map(|z| z.norm_sqr())
                .sum::<f64>()
                .sqrt();
            for z in g_trial.column_mut(col) {
                *z /= nrm;
            }
        }

        let mut bloch_all = Vec::with_capacity(nk);
        let mut eigenvalues = Vec::with_capacity(nk);
        let mut raw_overlaps = Vec::with_capacity(nk);
        let mut window_bands = Vec::with_capacity(nk);
        let mut frozen_bands = Vec::with_capacity(nk);

        for &kf in &k_fracs {
            let th = TAU * kf[0];
            let (ct, st) = (th.cos(), th.sin());
            let mut u = ComplexMatrix::zeros(6, 4).unwrap();
            // Band 0 (frozen): e_0
            u[(0, 0)] = Complex64::new(1.0, 0.0);
            let e0 = eps0_fn(kf);
            let e1 = eps1_fn(kf);
            if kf[0] < 0.4 {
                // Band 1: e_1 (smooth), Band 2: intr_a, Band 3: intr_b
                u[(1, 1)] = Complex64::new(1.0, 0.0);
                u[(2, 2)] = Complex64::new(ct, 0.0);
                u[(4, 2)] = Complex64::new(st, 0.0);
                u[(3, 3)] = Complex64::new(ct, 0.0);
                u[(5, 3)] = Complex64::new(st, 0.0);
                eigenvalues.push(vec![e0, e1, 0.40, 0.70]);
            } else {
                // Band crossing: Band 1: intr_a (at 0.00), Band 2: e_1 (smooth), Band 3: intr_b
                u[(2, 1)] = Complex64::new(ct, 0.0);
                u[(4, 1)] = Complex64::new(st, 0.0);
                u[(1, 2)] = Complex64::new(1.0, 0.0);
                u[(3, 3)] = Complex64::new(ct, 0.0);
                u[(5, 3)] = Complex64::new(st, 0.0);
                eigenvalues.push(vec![e0, 0.00, e1, 0.70]);
            }
            let a_k = gemm(&u, MatrixOp::Adjoint, &g_trial, MatrixOp::Identity).unwrap();
            bloch_all.push(u);
            raw_overlaps.push(a_k);
            window_bands.push(vec![0, 1, 2, 3]);
            frozen_bands.push(vec![0]);
        }

        let mut mmn = Vec::with_capacity(nk);
        for k in 0..nk {
            let mut row = Vec::with_capacity(bset.vectors.len());
            for nb in &neighbors[k] {
                let m = gemm(
                    &bloch_all[k],
                    MatrixOp::Adjoint,
                    &bloch_all[nb.neighbor_k_index],
                    MatrixOp::Identity,
                )
                .unwrap();
                row.push(m);
            }
            mmn.push(row);
        }

        let (projs, report) = disentangle_frozen_window(
            &window_bands,
            &frozen_bands,
            &raw_overlaps,
            &eigenvalues,
            &bset,
            &neighbors,
            &mmn,
            DisentangleOptions::default(),
        )
        .unwrap();

        assert!(report.converged, "SMV should converge: {report:?}");
        assert!(report.iterations > 0);
        assert!(
            report.initial_omega_i_bohr2 > 0.5,
            "expected contaminated initial Omega_I > 0.5, got {}",
            report.initial_omega_i_bohr2
        );
        assert!(
            report.final_omega_i_bohr2 < 1e-8,
            "expected converged Omega_I < 1e-8, got {}",
            report.final_omega_i_bohr2
        );
        assert!(report.final_omega_i_bohr2 < report.initial_omega_i_bohr2);
        assert!(report.max_frozen_eigenvalue_error_ha <= 1e-13);
        assert!(report.max_frozen_weight_defect <= 1e-13);

        let hks: Vec<ComplexMatrix> = projs.iter().map(|p| p.hamiltonian_k.clone()).collect();
        let hr = build_real_space_hamiltonian(cell, mesh, &k_fracs, &hks).unwrap();
        assert!(hr.hermiticity_defect() < 1e-13);

        // Off-grid Wannier interpolation must match exact [eps0(k'), eps1(k')]!
        for &k_off in &[[0.13, 0.37, 0.21], [0.42, 0.19, 0.63], [0.61, 0.05, 0.88]] {
            let got = hr.interpolate_eigenvalues(k_off).unwrap();
            let mut want = vec![eps0_fn(k_off), eps1_fn(k_off)];
            want.sort_by(f64::total_cmp);
            for (g, w) in got.iter().zip(&want) {
                assert!(
                    (g - w).abs() < 1e-8,
                    "off-grid k={k_off:?}: got {got:?}, want {want:?}"
                );
            }
        }
    }

    #[test]
    fn disentangle_fail_closed_too_many_frozen_bands() {
        let (_, bset, neighbors) = cubic_bset(5.0, [1, 1, 1]);
        let mut eye = ComplexMatrix::zeros(4, 4).unwrap();
        for i in 0..4 {
            eye[(i, i)] = Complex64::new(1.0, 0.0);
        }
        let mut ov = ComplexMatrix::zeros(4, 2).unwrap();
        ov[(0, 0)] = Complex64::new(1.0, 0.0);
        ov[(1, 1)] = Complex64::new(1.0, 0.0);
        let mmn = vec![vec![eye; bset.vectors.len()]];
        let err = disentangle_frozen_window(
            &[vec![0, 1, 2, 3]],
            &[vec![0, 1, 2]], // N_froz = 3 > N_orb = 2
            &[ov],
            &[vec![-0.3, -0.2, -0.1, 0.0]],
            &bset,
            &neighbors,
            &mmn,
            DisentangleOptions::default(),
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("trial orbitals"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn disentangle_fail_closed_frozen_band_outside_outer_window() {
        let (_, bset, neighbors) = cubic_bset(5.0, [1, 1, 1]);
        let mut eye = ComplexMatrix::zeros(4, 4).unwrap();
        for i in 0..4 {
            eye[(i, i)] = Complex64::new(1.0, 0.0);
        }
        let mut ov = ComplexMatrix::zeros(3, 2).unwrap();
        ov[(0, 0)] = Complex64::new(1.0, 0.0);
        ov[(1, 1)] = Complex64::new(1.0, 0.0);
        let mmn = vec![vec![eye; bset.vectors.len()]];
        let err = disentangle_frozen_window(
            &[vec![1, 2, 3]],
            &[vec![0, 1]], // band 0 is outside outer window [1, 2, 3]
            &[ov],
            &[vec![-0.3, -0.2, -0.1, 0.0]],
            &bset,
            &neighbors,
            &mmn,
            DisentangleOptions::default(),
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("outer window"),
            "unexpected error: {err}"
        );
    }
}
