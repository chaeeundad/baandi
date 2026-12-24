//! Explicit post-processing of the qualified 80 Ry rocksalt MgO O 2p subspace.
//! The caller authenticates the ADR 0059 export and its isolation evidence.
use super::{
    DEFAULT_DEGENERACY_TOLERANCE_HA, DEFAULT_SINGULAR_RCOND, DEFAULT_THERMAL_WINDOW_KT, ScfError,
    invalid, numerical,
};
use dft_geometry::Cell;
pub use dft_response::subspace::WsPoint;
use dft_response::{
    subspace::{RealSpaceHamiltonian, wigner_seitz_points},
    transport::OnsagerMomentsAu,
    transport_wannier::{WannierSubspaceSettings, wannier_subspace_crta},
};
use dft_units::{
    BOHR_IN_ANGSTROM, HARTREE_IN_EV, SIGMA_OVER_TAU_AU_TO_SI, T_KAPPA_OVER_TAU_AU_TO_SI,
    kelvin_to_hartree,
};

type Tensor = [[f64; 3]; 3];
pub struct Point {
    pub mu_ha: f64,
    pub sigma_over_tau: Tensor,
    pub seebeck: Tensor,
    pub kappa_over_tau: Tensor,
    pub moments: OnsagerMomentsAu,
    pub clusters: usize,
    pub multiplets: usize,
    pub max_dim: usize,
    pub max_spread_ha: f64,
    pub gamma_vbm_error_ha: f64,
    pub residual: f64,
    pub condition_number: f64,
}

/// O 2p at fixed VBM offsets. No Fermi solve, SCF or fallback to T1.
pub fn mgo_point(
    cell: &Cell,
    hr: &RealSpaceHamiltonian,
    vbm: f64,
    cbm: f64,
    temperature_k: f64,
    offset_ev: f64,
) -> Result<Point, ScfError> {
    if temperature_k != 300.
        || ![0.05, -0.15].contains(&offset_ev)
        || !vbm.is_finite()
        || !cbm.is_finite()
    {
        return Err(invalid(
            "wannier_subspace requires 300 K and VBM +0.05 or -0.15 eV",
        ));
    }
    // Cell indexes [Cartesian component][vector]. ADR 0059 and the
    // Fourier gradient index [vector][Cartesian component].
    let cols = cell.lattice_columns_bohr();
    let lat = std::array::from_fn(|j| [cols[0][j], cols[1][j], cols[2][j]]);
    let a = 2.106 / BOHR_IN_ANGSTROM;
    let expected = [[-a, 0., a], [0., a, a], [-a, a, 0.]];
    if lat
        .iter()
        .flatten()
        .zip(expected.iter().flatten())
        .any(|(x, y)| (x - y).abs() > 1e-10)
        || hr.num_wann != 3
        || hr.mesh != [14; 3]
        || hr.points != wigner_seitz_points(lat, hr.mesh).map_err(numerical)?
        || hr.points.len() != hr.hoppings.len()
        || hr.hoppings.iter().any(|h| h.rows() != 3 || h.cols() != 3)
    {
        return Err(invalid(
            "wannier_subspace requires the 14^3 MgO O 2p Wigner-Seitz export",
        ));
    }
    let kbt = kelvin_to_hartree(temperature_k);
    let mu = vbm + offset_ev / HARTREE_IN_EV;
    let gamma = hr.interpolate_eigenvalues([0.; 3]).map_err(numerical)?;
    // The ADR 0059 writer rounds each real and imaginary component to
    // eight decimal places in eV. Bound the spectral norm of that rounding
    // by three times the largest entry error (sum_R 1/g_R = 14^3).
    let rounding_ha = 3.0 * 14_f64.powi(3) * std::f64::consts::SQRT_2 * 0.5e-8 / HARTREE_IN_EV;
    let gamma_vbm_error_ha = (gamma[2] - vbm).abs();
    if gamma_vbm_error_ha > rounding_ha
        || gamma[2] - gamma[0] > DEFAULT_DEGENERACY_TOLERANCE_HA
        || cbm - mu <= DEFAULT_THERMAL_WINDOW_KT * kbt
    {
        return Err(invalid(
            "wannier_subspace: inconsistent Gamma VBM or thermally active conduction band",
        ));
    }
    let report = wannier_subspace_crta(
        hr,
        lat,
        cell.volume_bohr3(),
        mu,
        kbt,
        WannierSubspaceSettings {
            grid: [120; 3],
            degeneracy_tolerance_ha: DEFAULT_DEGENERACY_TOLERANCE_HA,
            thermal_window_kt: DEFAULT_THERMAL_WINDOW_KT,
            singular_rcond: DEFAULT_SINGULAR_RCOND,
        },
    )
    .map_err(numerical)?;
    let sol = report
        .solution
        .map_err(|_| numerical("wannier_subspace: singular L0"))?;
    let scale = |t: Tensor, f: f64| t.map(|row| row.map(|x| x * f));
    Ok(Point {
        gamma_vbm_error_ha,
        mu_ha: mu,
        sigma_over_tau: scale(sol.moments.l0, SIGMA_OVER_TAU_AU_TO_SI),
        seebeck: scale(sol.x_ha, -HARTREE_IN_EV / temperature_k),
        kappa_over_tau: scale(sol.schur_k_au, T_KAPPA_OVER_TAU_AU_TO_SI / temperature_k),
        moments: sol.moments,
        clusters: report.clusters_in_window,
        multiplets: report.multi_level_clusters_in_window,
        max_dim: report.max_cluster_dim,
        max_spread_ha: report.max_cluster_spread_ha,
        residual: sol.l0_solve_rel_residual,
        condition_number: sol.l0_condition_number,
    })
}
