//! Linearized Boltzmann electronic transport in the constant relaxation time
//! approximation (CRTA, Transport T1).
//!
//! Numerical core only: Hartree atomic units throughout, no file I/O, serde, or
//! logging. Orchestration (SCF/NSCF, scope guards, reference chemical potential)
//! lives in `dft-engine::transport`, and SI boundary formatting / CSV+JSON
//! writers live in `dft-cli`.
//!
//! Conventions (non-magnetic, spin-unpolarized):
//! - Transport moments:
//!   `L_m = (2 / Omega) sum_{k, n} w_k (v_{nk} outer v_{nk}) (e_{nk} - mu)^m (-df/de)`
//!   with spin factor 2 applied once, `sum_k w_k = 1` on a uniform full-BZ mesh,
//!   and `v_{nk}` in Hartree atomic units (`Ha * Bohr`) from
//!   `crate::velocity::velocity` (kinetic `k + G` plus nonlocal commutator
//!   `i [V_NL, r]`).
//! - Open-circuit sign convention (`e > 0`, `E = S grad T`):
//!   - `sigma / tau = e^2 L_0`
//!   - `L_0 X = L_1` solved via Cholesky factorization (never forming `L_0^-1`),
//!     giving `-e T S = X` (`S = -X / (e T)`).
//!   - `T kappa_e / tau = L_2 - L_1 X` (symmetric PSD Schur complement).
//! - Transport-significant degeneracies or near-degeneracies are never silently
//!   evaluated with individual-band diagonal velocities; they return an explicit
//!   diagnostic (`PointStatus::DegenerateStates`).

use crate::{ResponseError, input, numerical, velocity::velocity};
use dft_numerics::{
    RealMatrix,
    linalg::{ComplexMatrix, real_cholesky},
    symmetric_eigh,
};
use dft_physics::stress::ProjectorKGradient;

/// Default eigenvalue spacing (Ha) below which adjacent bands at the same k
/// point are treated as degenerate or near-degenerate (~0.272 meV).
pub const DEFAULT_DEGENERACY_TOLERANCE_HA: f64 = 1e-5;

/// Default minimum required headroom `(e_top(k) - mu) / (k_B T)` above `mu`
/// so truncated upper bands contribute negligibly to `L_0, L_1, L_2`.
pub const DEFAULT_THERMAL_WINDOW_KT: f64 = 20.0;

/// Default minimum reciprocal condition number `lambda_min / lambda_max` of
/// `L_0` required to solve `L_0 X = L_1`.
pub const DEFAULT_SINGULAR_RCOND: f64 = 1e-12;

/// Relative thermal activity threshold for declaring a degenerate cluster
/// transport-significant (`(1 + x^2) sech^2(x/2) >= tol * max_activity`).
pub const DEFAULT_THERMAL_ACTIVITY_REL_TOL: f64 = 1e-10;

/// Maximum permitted imaginary part on diagonal velocity elements
/// `<u_n | dH_k/dk_a | u_n>` (Ha * Bohr) for a Hermitian velocity operator.
pub const MAX_VELOCITY_IMAG_DIAG_AU: f64 = 1e-9;

/// Evaluation parameters for a CRTA transport point (Hartree atomic units).
#[derive(Clone, Copy, Debug)]
pub struct TransportPointConfig {
    pub degeneracy_tolerance_ha: f64,
    pub thermal_window_kt: f64,
    pub singular_rcond: f64,
    pub thermal_activity_rel_tol: f64,
}

impl Default for TransportPointConfig {
    fn default() -> Self {
        Self {
            degeneracy_tolerance_ha: DEFAULT_DEGENERACY_TOLERANCE_HA,
            thermal_window_kt: DEFAULT_THERMAL_WINDOW_KT,
            singular_rcond: DEFAULT_SINGULAR_RCOND,
            thermal_activity_rel_tol: DEFAULT_THERMAL_ACTIVITY_REL_TOL,
        }
    }
}

/// A cluster of two or more consecutive bands at one k point whose adjacent
/// eigenvalue gaps are at or below `degeneracy_tolerance_ha`.
#[derive(Clone, Copy, Debug)]
pub struct DegenerateCluster {
    /// 0-based inclusive start band index.
    pub band_start: usize,
    /// 0-based inclusive end band index (`band_end > band_start`).
    pub band_end: usize,
    pub min_energy_ha: f64,
    pub max_energy_ha: f64,
    pub max_adjacent_gap_ha: f64,
    /// Frobenius norm of off-diagonal velocity elements inside the cluster
    /// across all three Cartesian directions (Ha * Bohr), when available from
    /// wavefunctions.
    pub offdiag_velocity_norm_au: Option<f64>,
    /// Maximum spread `|v_{i,a} - v_{j,a}|` of diagonal velocities in the
    /// cluster (Ha * Bohr).
    pub diag_velocity_spread_au: f64,
}

/// Per-k eigenvalues, diagonal group velocities (Ha * Bohr), and degeneracy
/// cluster records.
#[derive(Clone, Debug)]
pub struct KBandVelocities {
    pub fractional: [f64; 3],
    pub weight: f64,
    pub eigenvalues_ha: Vec<f64>,
    pub velocities_au: Vec<[f64; 3]>,
    pub degenerate_clusters: Vec<DegenerateCluster>,
    pub max_velocity_imag_diag_au: f64,
}

/// Symmetric 3x3 Onsager transport moments `L_0, L_1, L_2` in Hartree atomic
/// units (`Bohr^-1 Ha^{m+1}`).
#[derive(Clone, Copy, Debug)]
pub struct OnsagerMomentsAu {
    pub l0: [[f64; 3]; 3],
    pub l1: [[f64; 3]; 3],
    pub l2: [[f64; 3]; 3],
}

/// Linear-system solution of the Onsager moments in Hartree atomic units
/// (or consistent dimensionless units when called on synthetic pairs).
#[derive(Clone, Copy, Debug)]
pub struct OnsagerSolutionAu {
    pub moments: OnsagerMomentsAu,
    /// Solution `X` of `L_0 X = L_1` (`-e T S = X`, Ha in atomic units).
    /// Note that `X` is NOT symmetric in general anisotropic crystals.
    pub x_ha: [[f64; 3]; 3],
    /// Schur complement `K = T * kappa_e / tau` (`Bohr^-1 Ha^3`), symmetric
    /// positive semidefinite (in `evaluate_transport_point_au` and
    /// `solve_onsager_from_pairs`, accumulated directly via the Lean-verified
    /// squared-sum identity `K = (2/Omega) sum_i w_i (-df/de)_i r_i outer r_i`
    /// with `r_i = (e_i - mu) v_i - X^T v_i`).
    pub schur_k_au: [[f64; 3]; 3],
    pub l0_min_eigenvalue_au: f64,
    pub l0_max_eigenvalue_au: f64,
    pub l0_condition_number: f64,
    pub l0_solve_rel_residual: f64,
    pub schur_max_asymmetry_au: f64,
    /// Unclamped minimum eigenvalue of `schur_k_au` (`Bohr^-1 Ha^3`) from
    /// `symmetric_eigh`, reported directly without clamping negative values.
    pub schur_min_eigenvalue_au: f64,
}

/// Successful evaluation of CRTA transport at one `(mu, T)` point in atomic units.
#[derive(Clone, Copy, Debug)]
pub struct TransportEvaluationAu {
    pub solution: OnsagerSolutionAu,
    /// Integrated electron count `2 * sum_{k, n} w_k f(e_{nk}; mu, T)`.
    pub electron_count: f64,
    /// Minimum headroom `min_k (e_top(k) - mu) / (k_B T)` across the k mesh.
    pub min_top_headroom_kt: f64,
}

/// Diagnostic when the computed bands do not cover the upper thermal window.
#[derive(Clone, Copy, Debug)]
pub struct InsufficientBandsInfo {
    pub k_index: usize,
    pub k_fractional: [f64; 3],
    pub top_energy_ha: f64,
    pub required_energy_ha: f64,
    pub headroom_kt: f64,
    pub required_window_kt: f64,
}

/// Diagnostic when a degenerate or near-degenerate band cluster carries
/// transport-significant thermal weight.
#[derive(Clone, Copy, Debug)]
pub struct DegenerateStateInfo {
    pub k_index: usize,
    pub k_fractional: [f64; 3],
    pub band_start: usize,
    pub band_end: usize,
    pub min_energy_ha: f64,
    pub max_energy_ha: f64,
    pub max_adjacent_gap_ha: f64,
    pub degeneracy_tolerance_ha: f64,
    pub min_distance_from_mu_kt: f64,
    pub thermal_activity: f64,
    pub relative_thermal_activity: f64,
    pub offdiag_velocity_norm_au: Option<f64>,
    pub diag_velocity_spread_au: f64,
}

/// Diagnostic when `L_0` is zero, indefinite, singular, or ill-conditioned.
#[derive(Clone, Copy, Debug)]
pub struct SingularL0Info {
    pub l0_min_eigenvalue_au: f64,
    pub l0_max_eigenvalue_au: f64,
    pub rcond: f64,
    pub required_rcond: f64,
    pub reason: &'static str,
}

/// Outcome of evaluating CRTA transport at one `(mu, T)` point.
#[derive(Clone, Copy, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum PointStatus {
    Ok(TransportEvaluationAu),
    InsufficientBands(InsufficientBandsInfo),
    DegenerateStates(DegenerateStateInfo),
    SingularL0(SingularL0Info),
}

/// Overflow-safe Fermi-Dirac occupation `f(e; mu, T) = 1 / (exp((e - mu) / kBT) + 1)`.
pub fn fermi_dirac(de_ha: f64, kbt_ha: f64) -> f64 {
    let x = de_ha / kbt_ha;
    let a = x.abs();
    if a > 700.0 {
        return if x > 0.0 { 0.0 } else { 1.0 };
    }
    let t = (-a).exp();
    if x >= 0.0 {
        t / (1.0 + t)
    } else {
        1.0 / (1.0 + t)
    }
}

/// Overflow-safe Fermi-Dirac derivative `-df/de = (1 / kBT) * f * (1 - f)` in
/// `Ha^-1`. Always finite and non-negative for `kbt_ha > 0`.
pub fn minus_df_de_au(de_ha: f64, kbt_ha: f64) -> f64 {
    let x = de_ha / kbt_ha;
    let a = x.abs();
    if a > 700.0 {
        return 0.0;
    }
    let t = (-a).exp();
    let denom = 1.0 + t;
    t / (kbt_ha * denom * denom)
}

/// Dimensionless thermal activity `(1 + x^2) * 4 * kBT * (-df/de)` where
/// `x = (e - mu) / kBT`. Peaks near 1 at `e = mu` and decays exponentially.
pub fn thermal_activity(de_ha: f64, kbt_ha: f64) -> f64 {
    let x = de_ha / kbt_ha;
    let a = x.abs();
    if a > 700.0 {
        return 0.0;
    }
    let t = (-a).exp();
    let denom = 1.0 + t;
    (1.0 + x * x) * (4.0 * t / (denom * denom))
}

fn pairwise_sum(values: &[f64]) -> f64 {
    match values.len() {
        0 => 0.0,
        1 => values[0],
        n => {
            let (l, r) = values.split_at(n / 2);
            pairwise_sum(l) + pairwise_sum(r)
        }
    }
}

fn wrap_unit(x: f64) -> f64 {
    let y = x - x.floor();
    if (1.0 - y).abs() < 1e-11 || y.abs() < 1e-11 {
        0.0
    } else {
        y
    }
}

/// Validate that `points` (`(fractional, weight)`) form a uniform full-BZ 3D
/// mesh with equal positive weights summing to 1 (no symmetry reduction, no
/// band-plot k-path). Returns the inferred `[nx, ny, nz]` mesh dimensions.
pub fn validate_uniform_full_bz_mesh(
    points: &[([f64; 3], f64)],
    expected_mesh: Option<[usize; 3]>,
    expected_shift: Option<[f64; 3]>,
) -> Result<[usize; 3], ResponseError> {
    if points.is_empty() {
        return Err(input("transport: k-point set is empty"));
    }
    for (i, &(k, w)) in points.iter().enumerate() {
        if k.iter().any(|x| !x.is_finite()) {
            return Err(input(format!(
                "transport: non-finite k-point coordinate at index {i}"
            )));
        }
        if !w.is_finite() || w <= 0.0 {
            return Err(input(format!(
                "transport: k-point weight must be positive (index {i}, weight {w}); band-plot k-paths are rejected"
            )));
        }
    }
    let weights: Vec<f64> = points.iter().map(|&(_, w)| w).collect();
    let wsum = pairwise_sum(&weights);
    if (wsum - 1.0).abs() > 1e-14 {
        return Err(input(format!(
            "transport: k-point weights must sum to 1 (got {wsum:.16}, diff {:.3e})",
            (wsum - 1.0).abs()
        )));
    }
    let n = points.len();
    let uniform_w = 1.0 / n as f64;
    for (i, &w) in weights.iter().enumerate() {
        if (w - uniform_w).abs() > 1e-12 * uniform_w {
            return Err(input(format!(
                "transport: non-uniform k-point weights detected (index {i}: {w:.12e} != 1/{n} = {uniform_w:.12e}); symmetry-reduced meshes and k-paths are not supported in T1"
            )));
        }
    }

    // Collect distinct wrapped coordinates along each axis (tolerance 1e-9).
    let mut axes: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let wrapped: Vec<[f64; 3]> = points
        .iter()
        .map(|&(k, _)| [wrap_unit(k[0]), wrap_unit(k[1]), wrap_unit(k[2])])
        .collect();
    for k in &wrapped {
        for a in 0..3 {
            if !axes[a].iter().any(|&v| (v - k[a]).abs() <= 1e-9) {
                axes[a].push(k[a]);
            }
        }
    }
    for axis in &mut axes {
        axis.sort_by(|a, b| a.total_cmp(b));
    }
    let inferred = [axes[0].len(), axes[1].len(), axes[2].len()];
    let prod = inferred[0]
        .checked_mul(inferred[1])
        .and_then(|v| v.checked_mul(inferred[2]))
        .ok_or_else(|| input("transport: k-mesh dimension overflow"))?;
    if prod != n {
        return Err(input(format!(
            "transport: k-point set ({n} points) is not a complete 3D uniform full-BZ product grid (axis counts {:?}, product {prod}); band-plot k-paths and reduced meshes are rejected",
            inferred
        )));
    }
    // Verify uniform spacing `1 / n_a` on every axis.
    for a in 0..3 {
        let m = inferred[a];
        let step = 1.0 / m as f64;
        let base = axes[a][0];
        if base < -1e-9 || base >= step + 1e-9 {
            return Err(input(format!(
                "transport: axis {a} k coordinates are not uniformly spaced across [0, 1)"
            )));
        }
        for (idx, &coord) in axes[a].iter().enumerate() {
            let expected = base + idx as f64 * step;
            if (coord - expected).abs() > 1e-8 {
                return Err(input(format!(
                    "transport: non-uniform k spacing on axis {a} (coordinate {coord:.9} != expected {expected:.9}); band-plot k-paths are rejected"
                )));
            }
        }
    }
    // Verify no duplicate grid points exist.
    let mut seen = vec![false; n];
    for (pt_idx, k) in wrapped.iter().enumerate() {
        let mut idx3 = [0usize; 3];
        for a in 0..3 {
            idx3[a] = axes[a]
                .iter()
                .position(|&v| (v - k[a]).abs() <= 1e-9)
                .ok_or_else(|| input("transport: internal k-mesh indexing error"))?;
        }
        let flat = (idx3[0] * inferred[1] + idx3[1]) * inferred[2] + idx3[2];
        if seen[flat] {
            return Err(input(format!(
                "transport: duplicate k point at index {pt_idx}"
            )));
        }
        seen[flat] = true;
    }

    if let Some(exp) = expected_mesh
        && inferred != exp
    {
        return Err(input(format!(
            "transport: k-point grid {:?} disagrees with requested mesh {:?}",
            inferred, exp
        )));
    }
    if let Some(shift) = expected_shift {
        for a in 0..3 {
            let step = 1.0 / inferred[a] as f64;
            let expected_base = wrap_unit(shift[a] * step);
            let actual_base = axes[a][0];
            let d = (actual_base - expected_base).abs();
            let wrap_d = d.min((d - step).abs());
            if wrap_d > 1e-8 {
                return Err(input(format!(
                    "transport: k-mesh shift on axis {a} disagrees with expected shift {}",
                    shift[a]
                )));
            }
        }
    }
    Ok(inferred)
}

/// Detect consecutive degenerate/near-degenerate clusters in sorted `eigenvalues`.
pub fn detect_degenerate_clusters(
    eigenvalues_ha: &[f64],
    velocities_au: &[[f64; 3]],
    full_velocity_matrices: Option<&[ComplexMatrix; 3]>,
    degeneracy_tolerance_ha: f64,
) -> Result<Vec<DegenerateCluster>, ResponseError> {
    if eigenvalues_ha.len() != velocities_au.len() {
        return Err(input(
            "transport: eigenvalues and velocities length mismatch",
        ));
    }
    if !degeneracy_tolerance_ha.is_finite() || degeneracy_tolerance_ha < 0.0 {
        return Err(input(
            "transport: degeneracy_tolerance_ha must be finite and non-negative",
        ));
    }
    for w in eigenvalues_ha.windows(2) {
        if !w[0].is_finite() || !w[1].is_finite() || w[0] > w[1] {
            return Err(input(
                "transport: eigenvalues at each k point must be finite and ascending",
            ));
        }
    }
    let nb = eigenvalues_ha.len();
    let mut clusters = Vec::new();
    let mut i = 0;
    while i < nb {
        let start = i;
        let mut max_gap = 0.0_f64;
        while i + 1 < nb && (eigenvalues_ha[i + 1] - eigenvalues_ha[i]) <= degeneracy_tolerance_ha {
            max_gap = max_gap.max(eigenvalues_ha[i + 1] - eigenvalues_ha[i]);
            i += 1;
        }
        let end = i;
        if end > start {
            let mut diag_spread = 0.0_f64;
            for b1 in start..=end {
                for b2 in (b1 + 1)..=end {
                    for (&v1, &v2) in velocities_au[b1].iter().zip(velocities_au[b2].iter()) {
                        diag_spread = diag_spread.max((v1 - v2).abs());
                    }
                }
            }
            let offdiag_norm = full_velocity_matrices.map(|p| {
                let mut sum_sq = 0.0_f64;
                for m in p {
                    for b1 in start..=end {
                        for b2 in start..=end {
                            if b1 != b2 {
                                sum_sq += m[(b1, b2)].norm_sqr();
                            }
                        }
                    }
                }
                sum_sq.sqrt()
            });
            clusters.push(DegenerateCluster {
                band_start: start,
                band_end: end,
                min_energy_ha: eigenvalues_ha[start],
                max_energy_ha: eigenvalues_ha[end],
                max_adjacent_gap_ha: max_gap,
                offdiag_velocity_norm_au: offdiag_norm,
                diag_velocity_spread_au: diag_spread,
            });
        }
        i += 1;
    }
    Ok(clusters)
}

/// Extract diagonal group velocities `<u_n | dH_k/dk | u_n>` (Ha * Bohr) and
/// degeneracy diagnostics for one k point, reusing `dft_response::velocity`.
pub fn extract_band_velocities(
    fractional: [f64; 3],
    weight: f64,
    momenta: &[[f64; 3]],
    projectors: Option<&ProjectorKGradient>,
    eigenvectors: &ComplexMatrix,
    eigenvalues_ha: &[f64],
    degeneracy_tolerance_ha: f64,
) -> Result<KBandVelocities, ResponseError> {
    let nb = eigenvectors.cols();
    if eigenvalues_ha.len() != nb {
        return Err(input(
            "transport: eigenvalue count disagrees with eigenvector columns",
        ));
    }
    let p = velocity(momenta, projectors, eigenvectors, eigenvectors)?;
    let mut velocities_au = Vec::with_capacity(nb);
    let mut max_imag = 0.0_f64;
    for b in 0..nb {
        let mut v = [0.0; 3];
        for a in 0..3 {
            let z = p[a][(b, b)];
            max_imag = max_imag.max(z.im.abs());
            v[a] = z.re;
        }
        velocities_au.push(v);
    }
    if !max_imag.is_finite() || max_imag > MAX_VELOCITY_IMAG_DIAG_AU {
        return Err(numerical(format!(
            "transport: diagonal velocity element has non-negligible imaginary part {max_imag:.3e} Ha*Bohr (limit {MAX_VELOCITY_IMAG_DIAG_AU:.1e})"
        )));
    }
    let degenerate_clusters = detect_degenerate_clusters(
        eigenvalues_ha,
        &velocities_au,
        Some(&p),
        degeneracy_tolerance_ha,
    )?;
    Ok(KBandVelocities {
        fractional,
        weight,
        eigenvalues_ha: eigenvalues_ha.to_vec(),
        velocities_au,
        degenerate_clusters,
        max_velocity_imag_diag_au: max_imag,
    })
}

/// Construct per-k transport data directly from eigenvalues and velocities
/// (for analytic models and unit tests without plane-wave wavefunctions).
pub fn from_band_data(
    fractional: [f64; 3],
    weight: f64,
    eigenvalues_ha: Vec<f64>,
    velocities_au: Vec<[f64; 3]>,
    degeneracy_tolerance_ha: f64,
) -> Result<KBandVelocities, ResponseError> {
    for v in &velocities_au {
        if v.iter().any(|x| !x.is_finite()) {
            return Err(input("transport: non-finite band velocity"));
        }
    }
    let degenerate_clusters = detect_degenerate_clusters(
        &eigenvalues_ha,
        &velocities_au,
        None,
        degeneracy_tolerance_ha,
    )?;
    Ok(KBandVelocities {
        fractional,
        weight,
        eigenvalues_ha,
        velocities_au,
        degenerate_clusters,
        max_velocity_imag_diag_au: 0.0,
    })
}

/// Accumulate symmetric 3x3 moments `L_m = prefactor * sum_i weight_i * (v_i outer v_i) * delta_i^m`
/// for `m = 0, 1, 2`. Used by both the production CRTA evaluator and the
/// anisotropic matrix verification test.
pub fn accumulate_moments_from_pairs(
    pairs: &[([f64; 3], f64, f64)],
    prefactor: f64,
) -> Result<OnsagerMomentsAu, ResponseError> {
    if !prefactor.is_finite() || prefactor <= 0.0 {
        return Err(input(
            "transport: moment prefactor must be finite and positive",
        ));
    }
    let mut l0 = [[0.0_f64; 3]; 3];
    let mut l1 = [[0.0_f64; 3]; 3];
    let mut l2 = [[0.0_f64; 3]; 3];
    for &(v, delta, weight) in pairs {
        if v.iter().any(|x| !x.is_finite())
            || !delta.is_finite()
            || !weight.is_finite()
            || weight < 0.0
        {
            return Err(input(
                "transport: non-finite velocity/energy or negative thermal weight",
            ));
        }
        if weight == 0.0 {
            continue;
        }
        let w0 = weight;
        let w1 = weight * delta;
        let w2 = w1 * delta;
        for a in 0..3 {
            for b in a..3 {
                let vv = v[a] * v[b];
                l0[a][b] += w0 * vv;
                l1[a][b] += w1 * vv;
                l2[a][b] += w2 * vv;
            }
        }
    }
    for a in 0..3 {
        for b in a..3 {
            l0[a][b] *= prefactor;
            l1[a][b] *= prefactor;
            l2[a][b] *= prefactor;
            if a != b {
                l0[b][a] = l0[a][b];
                l1[b][a] = l1[a][b];
                l2[b][a] = l2[a][b];
            }
        }
    }
    Ok(OnsagerMomentsAu { l0, l1, l2 })
}

fn mat3_to_real_matrix(m: &[[f64; 3]; 3]) -> Result<RealMatrix, ResponseError> {
    let mut data = Vec::with_capacity(9);
    // Column-major order for `RealMatrix`.
    for col in 0..3 {
        for row in m {
            data.push(row[col]);
        }
    }
    RealMatrix::new(3, 3, data).map_err(numerical)
}

fn real_matrix_to_mat3(m: &RealMatrix) -> [[f64; 3]; 3] {
    std::array::from_fn(|r| std::array::from_fn(|c| m[(r, c)]))
}

/// Solve `L_0 X = L_1` via Cholesky factorization (never forming `L_0^-1`) and
/// assemble the Schur complement `K = L_2 - L_1 X`.
pub fn solve_onsager_moments(
    moments: OnsagerMomentsAu,
    singular_rcond: f64,
) -> Result<Result<OnsagerSolutionAu, SingularL0Info>, ResponseError> {
    if !singular_rcond.is_finite() || singular_rcond <= 0.0 || singular_rcond >= 1.0 {
        return Err(input(
            "transport: singular_rcond must lie strictly in (0, 1)",
        ));
    }
    for m in [&moments.l0, &moments.l1, &moments.l2] {
        if m.iter().flatten().any(|v| !v.is_finite()) {
            return Err(numerical("transport: non-finite Onsager moment"));
        }
    }
    let l0_mat = mat3_to_real_matrix(&moments.l0)?;
    let (evals, _) = symmetric_eigh(&l0_mat).map_err(numerical)?;
    let l0_min = evals[0];
    let l0_max = evals[2];
    if !l0_min.is_finite() || !l0_max.is_finite() || l0_max <= 0.0 {
        return Ok(Err(SingularL0Info {
            l0_min_eigenvalue_au: l0_min,
            l0_max_eigenvalue_au: l0_max,
            rcond: 0.0,
            required_rcond: singular_rcond,
            reason: "L_0 has no positive spectral weight (zero carrier density or velocity in thermal window)",
        }));
    }
    let rcond = l0_min / l0_max;
    if l0_min <= 0.0 || rcond <= singular_rcond {
        return Ok(Err(SingularL0Info {
            l0_min_eigenvalue_au: l0_min,
            l0_max_eigenvalue_au: l0_max,
            rcond,
            required_rcond: singular_rcond,
            reason: "L_0 is singular or ill-conditioned (rank-deficient conductivity tensor)",
        }));
    }
    let Some(chol) = real_cholesky(&l0_mat).map_err(numerical)? else {
        return Ok(Err(SingularL0Info {
            l0_min_eigenvalue_au: l0_min,
            l0_max_eigenvalue_au: l0_max,
            rcond,
            required_rcond: singular_rcond,
            reason: "Cholesky factorization of L_0 failed (not numerically positive definite)",
        }));
    };
    let mut x_mat = mat3_to_real_matrix(&moments.l1)?;
    chol.solve_in_place(&mut x_mat).map_err(numerical)?;
    let x_ha = real_matrix_to_mat3(&x_mat);

    // Relative residual ||L_0 X - L_1||_max / max(||L_1||_max, 1e-30).
    let l1_scale = moments
        .l1
        .iter()
        .flatten()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        .max(1e-30);
    let mut max_res = 0.0_f64;
    for (l0_row, l1_row) in moments.l0.iter().zip(moments.l1.iter()) {
        for (j, &l1_ij) in l1_row.iter().enumerate() {
            let prod: f64 = l0_row
                .iter()
                .zip(x_ha.iter())
                .map(|(&l0_ik, x_k)| l0_ik * x_k[j])
                .sum();
            max_res = max_res.max((prod - l1_ij).abs());
        }
    }
    let l0_solve_rel_residual = max_res / l1_scale;

    // Schur complement K = L_2 - L_1 X (exact order L_1 * X).
    let mut raw_k = [[0.0_f64; 3]; 3];
    for ((raw_row, l1_row), l2_row) in raw_k
        .iter_mut()
        .zip(moments.l1.iter())
        .zip(moments.l2.iter())
    {
        for (j, (raw_ij, &l2_ij)) in raw_row.iter_mut().zip(l2_row.iter()).enumerate() {
            let l1x: f64 = l1_row
                .iter()
                .zip(x_ha.iter())
                .map(|(&l1_ik, x_k)| l1_ik * x_k[j])
                .sum();
            *raw_ij = l2_ij - l1x;
        }
    }
    let mut schur_max_asymmetry_au = 0.0_f64;
    let mut schur_k_au = raw_k;
    for i in 0..3 {
        for j in (i + 1)..3 {
            schur_max_asymmetry_au = schur_max_asymmetry_au.max((raw_k[i][j] - raw_k[j][i]).abs());
            let avg = 0.5 * (raw_k[i][j] + raw_k[j][i]);
            schur_k_au[i][j] = avg;
            schur_k_au[j][i] = avg;
        }
    }

    let k_mat = mat3_to_real_matrix(&schur_k_au)?;
    let (k_evals, _) = symmetric_eigh(&k_mat).map_err(numerical)?;
    let schur_min_eigenvalue_au = k_evals[0];

    Ok(Ok(OnsagerSolutionAu {
        moments,
        x_ha,
        schur_k_au,
        l0_min_eigenvalue_au: l0_min,
        l0_max_eigenvalue_au: l0_max,
        l0_condition_number: l0_max / l0_min,
        l0_solve_rel_residual,
        schur_max_asymmetry_au,
        schur_min_eigenvalue_au,
    }))
}

/// Accumulate `K = T * kappa_e / tau` directly via the Lean-verified squared-sum
/// identity (`BaandiMath.Transport.schur_complement_quad_form`):
/// `K = prefactor * sum_i weight_i * (r_i outer r_i)` where
/// `r_i = delta_i * v_i - X^T * v_i`, reusing the existing solution `X` of
/// `L_0 X = L_1` without forming the cancellation-prone subtraction `L_2 - L_1 X`.
///
/// Returns `(schur_k_au, schur_max_asymmetry_au, schur_min_eigenvalue_au)` with
/// no eigenvalue clamping.
pub fn accumulate_schur_squared_sum_from_pairs(
    pairs: &[([f64; 3], f64, f64)],
    prefactor: f64,
    x_ha: &[[f64; 3]; 3],
) -> Result<([[f64; 3]; 3], f64, f64), ResponseError> {
    if !prefactor.is_finite() || prefactor <= 0.0 {
        return Err(input(
            "transport: Schur squared-sum prefactor must be finite and positive",
        ));
    }
    if x_ha.iter().flatten().any(|v| !v.is_finite()) {
        return Err(numerical("transport: non-finite X in Schur squared-sum"));
    }
    let mut raw_k = [[0.0_f64; 3]; 3];
    for &(v, delta, weight) in pairs {
        if v.iter().any(|x| !x.is_finite())
            || !delta.is_finite()
            || !weight.is_finite()
            || weight < 0.0
        {
            return Err(input(
                "transport: non-finite velocity/energy or negative thermal weight",
            ));
        }
        if weight == 0.0 {
            continue;
        }
        // r_a = delta * v_a - (X^T v)_a = delta * v_a - sum_k X[k][a] * v[k]
        let mut r = [0.0_f64; 3];
        for (a, ra) in r.iter_mut().enumerate() {
            let xtv = x_ha[0][a] * v[0] + x_ha[1][a] * v[1] + x_ha[2][a] * v[2];
            *ra = delta * v[a] - xtv;
        }
        for a in 0..3 {
            let wr_a = weight * r[a];
            for b in 0..3 {
                raw_k[a][b] += wr_a * r[b];
            }
        }
    }
    for row in &mut raw_k {
        for val in row {
            *val *= prefactor;
        }
    }
    let mut max_asym = 0.0_f64;
    let mut schur_k_au = raw_k;
    for i in 0..3 {
        for j in (i + 1)..3 {
            max_asym = max_asym.max((raw_k[i][j] - raw_k[j][i]).abs());
            let avg = 0.5 * (raw_k[i][j] + raw_k[j][i]);
            schur_k_au[i][j] = avg;
            schur_k_au[j][i] = avg;
        }
    }
    if schur_k_au.iter().flatten().any(|v| !v.is_finite()) {
        return Err(numerical("transport: non-finite Schur squared-sum tensor"));
    }
    let k_mat = mat3_to_real_matrix(&schur_k_au)?;
    let (k_evals, _) = symmetric_eigh(&k_mat).map_err(numerical)?;
    Ok((schur_k_au, max_asym, k_evals[0]))
}

/// Accumulate `L_0, L_1, L_2` from `(v, delta, weight)` pairs, solve `L_0 X = L_1`,
/// and accumulate `K = T * kappa_e / tau` via the squared-sum identity
/// `accumulate_schur_squared_sum_from_pairs` reusing `X`.
pub fn solve_onsager_from_pairs(
    pairs: &[([f64; 3], f64, f64)],
    prefactor: f64,
    singular_rcond: f64,
) -> Result<Result<OnsagerSolutionAu, SingularL0Info>, ResponseError> {
    let moments = accumulate_moments_from_pairs(pairs, prefactor)?;
    match solve_onsager_moments(moments, singular_rcond)? {
        Ok(mut sol) => {
            let (schur_k_au, schur_max_asymmetry_au, schur_min_eigenvalue_au) =
                accumulate_schur_squared_sum_from_pairs(pairs, prefactor, &sol.x_ha)?;
            sol.schur_k_au = schur_k_au;
            sol.schur_max_asymmetry_au = schur_max_asymmetry_au;
            sol.schur_min_eigenvalue_au = schur_min_eigenvalue_au;
            Ok(Ok(sol))
        }
        Err(singular) => Ok(Err(singular)),
    }
}

/// Evaluate CRTA Boltzmann transport moments and linear-system solution at one
/// `(mu_ha, kbt_ha)` point in Hartree atomic units.
///
/// Precondition: `k_data` comes from a validated uniform full-BZ mesh whose
/// weights sum to 1 (`validate_uniform_full_bz_mesh`), non-magnetic spin factor
/// `2.0 / volume_bohr3` is applied once.
pub fn evaluate_transport_point_au(
    k_data: &[KBandVelocities],
    volume_bohr3: f64,
    mu_ha: f64,
    kbt_ha: f64,
    config: TransportPointConfig,
) -> Result<PointStatus, ResponseError> {
    if k_data.is_empty() {
        return Err(input("transport: empty k-point data"));
    }
    if !volume_bohr3.is_finite() || volume_bohr3 <= 0.0 {
        return Err(input("transport: cell volume must be finite and positive"));
    }
    if !mu_ha.is_finite() || !kbt_ha.is_finite() || kbt_ha <= 0.0 {
        return Err(input(
            "transport: chemical potential must be finite and temperature k_B T > 0",
        ));
    }
    if !config.thermal_window_kt.is_finite() || config.thermal_window_kt <= 0.0 {
        return Err(input(
            "transport: thermal_window_kt must be finite and positive",
        ));
    }
    if !config.thermal_activity_rel_tol.is_finite() || config.thermal_activity_rel_tol <= 0.0 {
        return Err(input(
            "transport: thermal_activity_rel_tol must be finite and positive",
        ));
    }

    // 1. Check band-window sufficiency above mu at every k point.
    let required_top_ha = mu_ha + config.thermal_window_kt * kbt_ha;
    let mut min_headroom_kt = f64::INFINITY;
    for (k_idx, kd) in k_data.iter().enumerate() {
        let Some(&top) = kd.eigenvalues_ha.last() else {
            return Err(input("transport: k point has zero bands"));
        };
        let headroom_kt = (top - mu_ha) / kbt_ha;
        min_headroom_kt = min_headroom_kt.min(headroom_kt);
        if top < required_top_ha {
            return Ok(PointStatus::InsufficientBands(InsufficientBandsInfo {
                k_index: k_idx,
                k_fractional: kd.fractional,
                top_energy_ha: top,
                required_energy_ha: required_top_ha,
                headroom_kt,
                required_window_kt: config.thermal_window_kt,
            }));
        }
    }

    // 2. Check for transport-significant degeneracies or near-degeneracies.
    //    Use relative thermal activity so both metals (max ~ 1) and doped
    //    semiconductors with mu inside a gap are audited reliably.
    let mut max_activity = 0.0_f64;
    for kd in k_data {
        for &e in &kd.eigenvalues_ha {
            max_activity = max_activity.max(thermal_activity(e - mu_ha, kbt_ha));
        }
    }
    if max_activity > 0.0 {
        let mut worst: Option<DegenerateStateInfo> = None;
        for (k_idx, kd) in k_data.iter().enumerate() {
            for cluster in &kd.degenerate_clusters {
                let mut cluster_act = 0.0_f64;
                let mut min_dist_kt = f64::INFINITY;
                for &e in &kd.eigenvalues_ha[cluster.band_start..=cluster.band_end] {
                    cluster_act = cluster_act.max(thermal_activity(e - mu_ha, kbt_ha));
                    min_dist_kt = min_dist_kt.min(((e - mu_ha) / kbt_ha).abs());
                }
                let rel_act = cluster_act / max_activity;
                if rel_act >= config.thermal_activity_rel_tol {
                    let info = DegenerateStateInfo {
                        k_index: k_idx,
                        k_fractional: kd.fractional,
                        band_start: cluster.band_start,
                        band_end: cluster.band_end,
                        min_energy_ha: cluster.min_energy_ha,
                        max_energy_ha: cluster.max_energy_ha,
                        max_adjacent_gap_ha: cluster.max_adjacent_gap_ha,
                        degeneracy_tolerance_ha: config.degeneracy_tolerance_ha,
                        min_distance_from_mu_kt: min_dist_kt,
                        thermal_activity: cluster_act,
                        relative_thermal_activity: rel_act,
                        offdiag_velocity_norm_au: cluster.offdiag_velocity_norm_au,
                        diag_velocity_spread_au: cluster.diag_velocity_spread_au,
                    };
                    if worst.is_none_or(|w| info.thermal_activity > w.thermal_activity) {
                        worst = Some(info);
                    }
                }
            }
        }
        if let Some(info) = worst {
            return Ok(PointStatus::DegenerateStates(info));
        }
    }

    // 3. Accumulate L_0, L_1, L_2 with spin factor 2 applied exactly once,
    //    and integrate electron count N(mu, T).
    let mut pairs = Vec::with_capacity(k_data.iter().map(|kd| kd.eigenvalues_ha.len()).sum());
    let mut electron_count = 0.0_f64;
    for kd in k_data {
        for (&e, &v) in kd.eigenvalues_ha.iter().zip(&kd.velocities_au) {
            let de = e - mu_ha;
            electron_count += 2.0 * kd.weight * fermi_dirac(de, kbt_ha);
            let w_therm = kd.weight * minus_df_de_au(de, kbt_ha);
            if w_therm > 0.0 {
                pairs.push((v, de, w_therm));
            }
        }
    }
    // 4. Accumulate moments, solve L_0 X = L_1, and accumulate K = T * kappa_e / tau
    //    via the Lean-verified squared-sum identity reusing X (no subtraction cancellation).
    match solve_onsager_from_pairs(&pairs, 2.0 / volume_bohr3, config.singular_rcond)? {
        Ok(solution) => Ok(PointStatus::Ok(TransportEvaluationAu {
            solution,
            electron_count,
            min_top_headroom_kt: min_headroom_kt,
        })),
        Err(singular) => Ok(PointStatus::SingularL0(singular)),
    }
}
