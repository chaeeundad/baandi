//! R4a (`docs/roadmap/rpa-crpa-plan.md` 2.8, 2.11; ADR 0059): atomic-orbital
//! projection onto a band window, Loewdin orthonormalization, subspace weights
//! `p_mk` (for R5 cRPA projector exclusion), Wigner-Seitz supercell hoppings
//! `H(R)` and Wannier band interpolation.
//!
//! Pure numerical core: no I/O, serde or logging. Hartree atomic units
//! throughout (energies in Ha, lengths in Bohr, fractional k in `[0, 1)`).
use crate::{ResponseError, input, numerical};
use dft_numerics::linalg::{ComplexMatrix, MatrixOp, gemm, hermitian_eigh};
use num_complex::Complex64;
use std::collections::BTreeMap;
use std::f64::consts::TAU;

/// Default lower bound on the smallest eigenvalue of the projection overlap
/// `S = A^H A`. Overlaps at or below this value indicate a rank-deficient trial
/// orbital set in the chosen band window and are rejected.
pub const DEFAULT_SINGULAR_TOLERANCE: f64 = 1e-10;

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
