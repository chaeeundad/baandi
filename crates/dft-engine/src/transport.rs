//! Transport T1 orchestration: 3D bulk linearized Boltzmann electronic
//! transport in the constant relaxation time approximation (CRTA) from
//! verified BAANDI NSCF eigenstates.
//!
//! Scope enforced fail-closed in T1:
//! - Non-magnetic (spin-unpolarized, one density channel).
//! - Norm-conserving (NC) pseudopotentials only (USPP/PAW rejected).
//! - Pure plane-wave Hamiltonian (mixed-basis, solvation, embedding, Hubbard rejected).
//! - Serial execution only (`ranks == 1`).
//! - Uniform full-BZ k-point mesh with equal positive weights summing to 1
//!   (band-plot k-paths and symmetry-reduced meshes rejected).
//! - Non-degenerate group velocities via `dft_response::velocity::velocity`
//!   (including the nonlocal commutator `i [V_NL, r]`); transport-significant
//!   degeneracies or near-degeneracies are diagnosed and never silently evaluated.
//! - Constant relaxation time `tau` is NEVER invented; conductivity tensors are
//!   reported strictly as `sigma / tau` (`S/(m*s)`) and `kappa_e / tau`
//!   (`W/(m*K*s)`), with Seebeck `S` (`V/K`) under `e > 0`, `E = S grad T`.

use crate::{
    model::ScfError,
    refscf::nscf::{BandOptions, BandSolver, NoStore, nscf_bands_with},
    refstart::StartInput,
};
use dft_geometry::kpoints::KPoint;
use dft_numerics::linalg::ComplexMatrix;
use dft_physics::{data::Array3, hamiltonian::Species};
use dft_response::transport::{
    DEFAULT_DEGENERACY_TOLERANCE_HA, DEFAULT_SINGULAR_RCOND, DEFAULT_THERMAL_ACTIVITY_REL_TOL,
    DEFAULT_THERMAL_WINDOW_KT, DegenerateStateInfo, FermiLevelStatus, InsufficientBandsInfo,
    KBandVelocities, OnsagerMomentsAu, PointStatus, SingularL0Info, TransportPointConfig,
    TricubicHermiteGrid, UncertifiedCrossingInfo, UncertifiedTopBandInfo,
    evaluate_transport_point_au, extract_band_velocities, solve_direct_fermi_level_status_ha,
    validate_uniform_full_bz_mesh,
};
pub use dft_response::transport::{DEFAULT_TRICUBIC_SUBDIVISIONS, TransportQuadrature};
use dft_units::{
    HARTREE_IN_EV, SIGMA_OVER_TAU_AU_TO_SI, T_KAPPA_OVER_TAU_AU_TO_SI, kelvin_to_hartree,
};

/// Reference energy convention for user-supplied chemical potentials `mu`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MuReference {
    /// Relative to the intrinsic Fermi-Dirac chemical potential `mu_0(T)` solved
    /// on the NSCF k-mesh at temperature `T` for charge neutrality `N(mu_0, T) = N_e`.
    Fermi,
    /// Absolute Kohn-Sham eigenvalue scale (BAANDI `G = 0` convention).
    Absolute,
    /// Relative to the sampled valence band maximum (insulators with even
    /// electron count and positive gap only).
    Vbm,
}

impl MuReference {
    pub fn name(self) -> &'static str {
        match self {
            Self::Fermi => "fermi",
            Self::Absolute => "absolute",
            Self::Vbm => "vbm",
        }
    }
    pub fn description(self) -> &'static str {
        match self {
            Self::Fermi => {
                "relative to uniquely resolved Fermi-Dirac chemical potential mu_0(T) satisfying N(mu_0, T) = N_e under the selected quadrature (direct NSCF mesh or tricubic_hermite subgrid); wide-gap f64 plateaus where mu_0 is underdetermined are rejected fail-closed in favor of \"vbm\" or \"absolute\""
            }
            Self::Absolute => {
                "absolute Kohn-Sham eigenvalue scale (BAANDI G=0 convention; reference_energy = 0)"
            }
            Self::Vbm => {
                "relative to sampled valence band maximum (VBM) on the NSCF mesh (insulators only)"
            }
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "fermi" => Some(Self::Fermi),
            "absolute" => Some(Self::Absolute),
            "vbm" => Some(Self::Vbm),
            _ => None,
        }
    }
}

/// Settings for [`transport`].
#[derive(Clone, Debug)]
pub struct TransportOptions {
    /// Number of NSCF bands per k point (`None` = `ceil(electrons / 2) + 8`,
    /// clamped to the smallest k-point PW basis size).
    pub bands: Option<usize>,
    /// NSCF eigensolver (default `BandSolver::Dense`).
    pub solver: BandSolver,
    /// Fresh residual certificate `||H psi - e psi||` per band (Ha, default `1e-10`).
    pub eigen_tolerance_ha: f64,
    /// Optional expected uniform full-BZ k-mesh dimensions `[nx, ny, nz]`.
    pub expected_k_mesh: Option<[usize; 3]>,
    /// Optional expected Monkhorst-Pack shift `[sx, sy, sz]` (`0.0` or `0.5`).
    pub expected_k_shift: Option<[f64; 3]>,
    /// Evaluation temperatures in Kelvin (must be non-empty, finite, positive).
    pub temperatures_k: Vec<f64>,
    /// Chemical potential offsets in eV relative to `mu_reference`.
    pub mu_offsets_ev: Vec<f64>,
    /// Reference energy convention for `mu_offsets_ev`.
    pub mu_reference: MuReference,
    /// Eigenvalue spacing (Ha) below which adjacent bands form a degenerate
    /// cluster (default `1e-5` Ha).
    pub degeneracy_tolerance_ha: f64,
    /// Minimum required upper-band headroom `(e_top - mu) / (k_B T)` (default `20.0`).
    pub thermal_window_kt: f64,
    /// Minimum reciprocal condition number `lambda_min / lambda_max` of `L_0`
    /// (default `1e-12`).
    pub singular_rcond: f64,
    /// Relative thermal activity floor for declaring a degeneracy significant
    /// (default `1e-10`).
    pub thermal_activity_rel_tol: f64,
    /// Brillouin-zone quadrature method (`TricubicHermite` default with
    /// `subdivisions = 12` for tested fixed-mu 3D non-magnetic NC pure-PW bcc Na
    /// and n-type MgO only; `Direct` is opt-in diagnostic/unconverged only).
    pub quadrature: TransportQuadrature,
}

impl Default for TransportOptions {
    fn default() -> Self {
        Self {
            bands: None,
            solver: BandSolver::Dense,
            eigen_tolerance_ha: 1e-10,
            expected_k_mesh: None,
            expected_k_shift: None,
            temperatures_k: vec![300.0],
            mu_offsets_ev: vec![0.0],
            mu_reference: MuReference::Fermi,
            degeneracy_tolerance_ha: DEFAULT_DEGENERACY_TOLERANCE_HA,
            thermal_window_kt: DEFAULT_THERMAL_WINDOW_KT,
            singular_rcond: DEFAULT_SINGULAR_RCOND,
            thermal_activity_rel_tol: DEFAULT_THERMAL_ACTIVITY_REL_TOL,
            quadrature: TransportQuadrature::default(),
        }
    }
}

/// SI transport tensors and atomic-unit diagnostics for one valid `(T, mu)` point.
#[derive(Clone, Copy, Debug)]
pub struct TransportPointTensors {
    /// `sigma / tau` in `S / (m * s)` (symmetric 3x3).
    pub sigma_over_tau_s_per_m_s: [[f64; 3]; 3],
    /// Seebeck tensor `S` in `V / K` (general 3x3; `e > 0`, `E = S grad T`).
    pub seebeck_v_per_k: [[f64; 3]; 3],
    /// Electronic thermal conductivity over relaxation time `kappa_e / tau` in
    /// `W / (m * K * s)` (symmetric PSD 3x3).
    pub kappa_e_over_tau_w_per_m_k_s: [[f64; 3]; 3],
    /// Raw Onsager moments `L_0, L_1, L_2` in Hartree atomic units.
    pub moments_au: OnsagerMomentsAu,
    /// Integrated electron count `N(mu, T)` per unit cell.
    pub electron_count: f64,
    pub min_top_headroom_kt: f64,
    pub l0_min_eigenvalue_au: f64,
    pub l0_max_eigenvalue_au: f64,
    pub l0_condition_number: f64,
    pub l0_solve_rel_residual: f64,
    pub schur_max_asymmetry_au: f64,
    pub schur_min_eigenvalue_au: f64,
}

/// Outcome for one `(T, mu)` point.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum TransportPointOutcome {
    Ok(TransportPointTensors),
    InsufficientBands {
        info: InsufficientBandsInfo,
        reason: String,
    },
    UncertifiedTopBandHeadroom {
        info: UncertifiedTopBandInfo,
        reason: String,
    },
    DegenerateStates {
        info: DegenerateStateInfo,
        reason: String,
    },
    UncertifiedBandCrossing {
        info: UncertifiedCrossingInfo,
        reason: String,
    },
    SingularL0 {
        info: SingularL0Info,
        reason: String,
    },
}

/// Complete record for one `(T, mu)` evaluation point.
#[derive(Clone, Debug)]
pub struct TransportPointRecord {
    pub temperature_k: f64,
    pub mu_relative_ev: f64,
    pub mu_absolute_ev: f64,
    pub mu_absolute_ha: f64,
    pub reference_energy_ev: f64,
    pub reference_energy_ha: f64,
    pub outcome: TransportPointOutcome,
}

/// Complete output of [`transport`].
#[derive(Clone, Debug)]
pub struct TransportResult {
    pub k_mesh: [usize; 3],
    pub k_points: usize,
    pub k_weight_sum: f64,
    pub bands: usize,
    pub electrons: f64,
    pub cell_volume_bohr3: f64,
    pub solver: BandSolver,
    pub eigen_tolerance_ha: f64,
    pub max_residual_ha: f64,
    pub rms_residual_ha: f64,
    pub basis_sizes: (usize, usize),
    pub max_velocity_imag_diag_au: f64,
    pub mu_reference: MuReference,
    pub quadrature: TransportQuadrature,
    pub degeneracy_tolerance_ha: f64,
    pub thermal_window_kt: f64,
    pub singular_rcond: f64,
    pub points: Vec<TransportPointRecord>,
    /// Per-k eigenvalues and diagonal velocities (retained for diagnostics and
    /// external validation / BoltzTraP2 export).
    pub k_band_data: Vec<KBandVelocities>,
}

fn invalid(msg: &'static str) -> ScfError {
    ScfError::InvalidInput(msg)
}

fn numerical(e: impl std::fmt::Display) -> ScfError {
    ScfError::Numerical(format!("transport: {e}"))
}

fn format_insufficient_bands(info: &InsufficientBandsInfo, mu_abs_ev: f64, temp_k: f64) -> String {
    format!(
        "insufficient bands for thermal window at T={temp_k} K, mu={mu_abs_ev:.6} eV: \
         k_index={} frac={:?} top_band={:.6} eV ({:.6} Ha) < required={:.6} eV ({:.6} Ha); \
         headroom {:.2} kBT < required {:.2} kBT",
        info.k_index,
        info.k_fractional,
        info.top_energy_ha * HARTREE_IN_EV,
        info.top_energy_ha,
        info.required_energy_ha * HARTREE_IN_EV,
        info.required_energy_ha,
        info.headroom_kt,
        info.required_window_kt
    )
}

fn format_uncertified_top_band_headroom(
    info: &UncertifiedTopBandInfo,
    mu_abs_ev: f64,
    temp_k: f64,
) -> String {
    format!(
        "uncertified top-band thermal headroom (fail-closed) at T={temp_k} K, mu={mu_abs_ev:.6} eV: \
         k_index={} frac={:?} certified top-band enclosure [{:.6}, {:.6}] eV ([{:.6}, {:.6}] Ha), \
         required={:.6} eV ({:.6} Ha, {:.2} kBT), boxes_evaluated={}, max_depth={}: \
         continuous Bernstein certification exhausted its budget or precision margin without \
         certifying safe headroom or confirming an insufficient-bands witness",
        info.k_index,
        info.k_fractional,
        info.min_top_lower_bound_ha * HARTREE_IN_EV,
        info.min_top_upper_bound_ha * HARTREE_IN_EV,
        info.min_top_lower_bound_ha,
        info.min_top_upper_bound_ha,
        info.required_energy_ha * HARTREE_IN_EV,
        info.required_energy_ha,
        info.required_window_kt,
        info.boxes_evaluated,
        info.max_depth_reached,
    )
}

fn format_degenerate_states(info: &DegenerateStateInfo, mu_abs_ev: f64, temp_k: f64) -> String {
    let offdiag = info
        .offdiag_velocity_norm_au
        .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.3e} Ha*Bohr"));
    format!(
        "transport-significant (near-)degeneracy out of scope for T1 at T={temp_k} K, mu={mu_abs_ev:.6} eV: \
         k_index={} frac={:?} bands {}..={} (1-based), energy [{:.6}, {:.6}] eV, \
         max_adjacent_gap={:.3e} Ha (tol {:.3e} Ha), min_dist_to_mu={:.2} kBT, \
         rel_thermal_activity={:.3e}, offdiag_velocity_norm={offdiag}, diag_velocity_spread={:.3e} Ha*Bohr",
        info.k_index,
        info.k_fractional,
        info.band_start + 1,
        info.band_end + 1,
        info.min_energy_ha * HARTREE_IN_EV,
        info.max_energy_ha * HARTREE_IN_EV,
        info.max_adjacent_gap_ha,
        info.degeneracy_tolerance_ha,
        info.min_distance_from_mu_kt,
        info.relative_thermal_activity,
        info.diag_velocity_spread_au
    )
}

fn format_uncertified_crossing(
    info: &UncertifiedCrossingInfo,
    mu_abs_ev: f64,
    temp_k: f64,
) -> String {
    format!(
        "uncertified band-crossing exclusion (fail-closed) at T={temp_k} K, mu={mu_abs_ev:.6} eV: \
         k_index={} frac={:?} bands {}..={} (1-based), certified gap enclosure [{:.3e}, {:.3e}] Ha \
         (tol {:.3e} Ha), activity_ub={:.3e} (rel_ub={:.3e}), boxes_evaluated={}, max_depth={}: \
         continuous Bernstein certification exhausted its budget without certifying safe separation \
         or confirming a degenerate witness",
        info.k_index,
        info.k_fractional,
        info.band_start + 1,
        info.band_end + 1,
        info.min_gap_lower_bound_ha,
        info.min_gap_upper_bound_ha,
        info.degeneracy_tolerance_ha,
        info.max_activity_upper_bound,
        info.relative_activity_upper_bound,
        info.boxes_evaluated,
        info.max_depth_reached,
    )
}

fn format_singular_l0(info: &SingularL0Info, mu_abs_ev: f64, temp_k: f64) -> String {
    format!(
        "singular or ill-conditioned L_0 at T={temp_k} K, mu={mu_abs_ev:.6} eV: {} \
         (lambda_min={:.3e}, lambda_max={:.3e}, rcond={:.3e} <= {:.3e})",
        info.reason,
        info.l0_min_eigenvalue_au,
        info.l0_max_eigenvalue_au,
        info.rcond,
        info.required_rcond
    )
}

/// Run verified serial NC pure-PW NSCF on a uniform full-BZ k-mesh and compute
/// CRTA linearized Boltzmann transport tensors at all `(T, mu)` points.
pub fn transport(
    input: StartInput<'_>,
    density: &[Array3<f64>],
    points: &[KPoint],
    options: TransportOptions,
) -> Result<TransportResult, ScfError> {
    // 1. Fail-closed scope enforcement (T1 contract).
    if crate::parallel::SharedComm::active().is_some_and(|c| dft_mpi::Collective::size(&c) > 1) {
        return Err(invalid(
            "transport T1 supports serial execution only (MPI ranks > 1 is out of scope)",
        ));
    }
    if density.len() != 1 {
        return Err(invalid(
            "transport T1 supports spin-unpolarized (non-magnetic) densities only",
        ));
    }
    if input
        .potentials
        .iter()
        .any(|p| p.potential.class() != dft_upf::PseudopotentialClass::NormConserving)
    {
        return Err(invalid(
            "transport T1 supports norm-conserving pseudopotentials only (USPP/PAW out of scope)",
        ));
    }
    if input.options.mixed_basis.is_some() {
        return Err(invalid(
            "transport T1 supports pure plane-wave calculations only (mixed_basis out of scope)",
        ));
    }
    if input.options.embedding.is_some() {
        return Err(invalid(
            "transport T1 does not support [embedding] (bulk pure-PW only)",
        ));
    }
    if input.options.solvation.is_some() {
        return Err(invalid(
            "transport T1 does not support [solvation] (bulk pure-PW only)",
        ));
    }
    if input.options.hubbard.is_some() {
        return Err(invalid(
            "transport T1 does not support DFT+U [hubbard] (out of scope for T1)",
        ));
    }
    if input.options.local_mesh != crate::LocalMesh::Baandi {
        return Err(invalid(
            "transport T1 supports default pseudo.local_mesh = \"baandi\" only (unverified radial integration rules are rejected fail-closed)",
        ));
    }
    if input.options.radial_even_rule != crate::RadialEvenRule::Simpson3_8 {
        return Err(invalid(
            "transport T1 supports default radial_even_rule = \"simpson_3_8\" only (nonlocal velocity uses default radial quadrature)",
        ));
    }
    if let TransportQuadrature::TricubicHermite { subdivisions } = options.quadrature
        && subdivisions == 0
    {
        return Err(invalid(
            "transport: tricubic_hermite subgrid subdivisions must be >= 1",
        ));
    }
    if options.temperatures_k.is_empty()
        || options
            .temperatures_k
            .iter()
            .any(|t| !t.is_finite() || *t <= 0.0)
    {
        return Err(invalid(
            "transport: temperatures_k must be non-empty, finite, and strictly positive (K)",
        ));
    }
    if options.mu_offsets_ev.is_empty() || options.mu_offsets_ev.iter().any(|m| !m.is_finite()) {
        return Err(invalid(
            "transport: mu_offsets_ev must be non-empty and finite (eV)",
        ));
    }
    if !options.eigen_tolerance_ha.is_finite() || options.eigen_tolerance_ha <= 0.0 {
        return Err(invalid(
            "transport: eigen_tolerance_ha must be finite and positive",
        ));
    }
    if !options.degeneracy_tolerance_ha.is_finite() || options.degeneracy_tolerance_ha < 0.0 {
        return Err(invalid(
            "transport: degeneracy_tolerance_ha must be finite and non-negative",
        ));
    }
    if !options.thermal_window_kt.is_finite() || options.thermal_window_kt <= 0.0 {
        return Err(invalid(
            "transport: thermal_window_kt must be finite and positive",
        ));
    }
    if !options.singular_rcond.is_finite()
        || options.singular_rcond <= 0.0
        || options.singular_rcond >= 1.0
    {
        return Err(invalid(
            "transport: singular_rcond must lie strictly in (0, 1)",
        ));
    }

    // 2. Validate uniform full-BZ k-mesh with weights summing to 1.
    let raw_pts: Vec<([f64; 3], f64)> = points.iter().map(|p| (p.fractional, p.weight)).collect();
    let k_mesh =
        validate_uniform_full_bz_mesh(&raw_pts, options.expected_k_mesh, options.expected_k_shift)
            .map_err(numerical)?;
    let k_weight_sum: f64 = points.iter().map(|p| p.weight).sum();

    // 3. Determine basis sizes and band count.
    let cell = input.cell;
    let volume = cell.volume_bohr3();
    let cutoff = input.options.cutoff_hartree;
    let mut basis_sizes = (usize::MAX, 0usize);
    for p in points {
        let b = dft_basis::PlaneWaveBasis::at_k(cell, dft_units::Hartree(cutoff), p.fractional)
            .map_err(numerical)?;
        basis_sizes.0 = basis_sizes.0.min(b.vectors().len());
        basis_sizes.1 = basis_sizes.1.max(b.vectors().len());
    }
    let electrons: f64 = input
        .atoms
        .iter()
        .map(|a| {
            input
                .potentials
                .iter()
                .find(|p| p.label == a.species)
                .map(|p| p.potential.z_valence())
                .ok_or_else(|| invalid("transport: missing species potential"))
        })
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .sum();
    let default_bands = ((electrons / 2.0).ceil() as usize + 8).min(basis_sizes.0);
    let bands = options.bands.unwrap_or(default_bands);
    if bands == 0 || bands > basis_sizes.0 {
        return Err(invalid(
            "transport: requested band count must be positive and at most the smallest k basis size",
        ));
    }

    let (atoms, potentials, lattice_columns_bohr) = (
        input.atoms,
        input.potentials,
        input.cell.lattice_columns_bohr(),
    );

    // 4. Run high-precision certified serial NSCF on the full-BZ mesh.
    let band_options = BandOptions::new(bands, options.eigen_tolerance_ha, options.solver);
    let nscf = nscf_bands_with(
        input,
        density,
        points,
        band_options,
        &crate::refscf::metric::Serial,
        &mut NoStore,
    )?;
    let spectra = &nscf.channels[0];
    let mut max_residual_ha = 0.0_f64;
    let mut sq_res_sum = 0.0_f64;
    let mut res_count = 0usize;
    for b in spectra {
        for &r in &b.residuals {
            max_residual_ha = max_residual_ha.max(r);
            sq_res_sum += r * r;
            res_count += 1;
        }
    }
    let rms_residual_ha = if res_count > 0 {
        (sq_res_sum / res_count as f64).sqrt()
    } else {
        0.0
    };

    // 5. Compute group velocities reusing `dft_response::velocity::velocity`
    //    with the full NC nonlocal projector k-gradient.
    let positions: Vec<Vec<[f64; 3]>> = potentials
        .iter()
        .map(|p| {
            atoms
                .iter()
                .filter(|a| a.species == p.label)
                .map(|a| cell.fractional_to_cartesian_bohr(a.fractional_position))
                .collect()
        })
        .collect();
    let species: Vec<Species<'_>> = potentials
        .iter()
        .zip(&positions)
        .filter(|(_, r)| !r.is_empty())
        .map(|(p, r)| Species {
            potential: p.potential,
            positions_bohr: r,
        })
        .collect();

    let mut k_band_data = Vec::with_capacity(points.len());
    let mut max_velocity_imag_diag_au = 0.0_f64;
    for (k, (spectrum, basis)) in spectra.iter().zip(&nscf.bases).enumerate() {
        let n_pw = basis.vectors().len();
        if spectrum.rows.len() != n_pw {
            return Err(numerical(
                "serial NSCF eigenvector rows differ from k basis",
            ));
        }
        // Reorder rows into global basis order if needed (identity on serial).
        let is_identity = spectrum.rows.iter().enumerate().all(|(i, &g)| i == g);
        let ordered;
        let vecs: &ComplexMatrix = if is_identity {
            &spectrum.eigenvectors
        } else {
            let mut full = ComplexMatrix::zeros(n_pw, bands).map_err(numerical)?;
            for (local_i, &g) in spectrum.rows.iter().enumerate() {
                for b in 0..bands {
                    full[(g, b)] = spectrum.eigenvectors[(local_i, b)];
                }
            }
            ordered = full;
            &ordered
        };
        let momenta: Vec<[f64; 3]> = basis.momenta().iter().map(|g| g.cartesian).collect();
        let projectors = dft_physics::stress::projector_k_gradient(basis, volume, &species)
            .map_err(numerical)?;
        let kd = extract_band_velocities(
            points[k].fractional,
            points[k].weight,
            &momenta,
            Some(&projectors),
            vecs,
            &spectrum.eigenvalues,
            options.degeneracy_tolerance_ha,
        )
        .map_err(numerical)?;
        max_velocity_imag_diag_au = max_velocity_imag_diag_au.max(kd.max_velocity_imag_diag_au);
        k_band_data.push(kd);
    }

    // 6. Precompute VBM if requested (fails cleanly for metals / odd electron count).
    let vbm_ha = if options.mu_reference == MuReference::Vbm {
        let half = nscf.electrons / 2.0;
        if (half - half.round()).abs() > 1e-8 || half.round() < 1.0 {
            return Err(invalid(
                "transport: mu_reference = \"vbm\" requires an even-electron insulator; use \"fermi\" or \"absolute\"",
            ));
        }
        let occ = half.round() as usize;
        if bands <= occ {
            return Err(ScfError::InsufficientBands {
                bands,
                occupied: occ,
            });
        }
        let mut vbm = f64::NEG_INFINITY;
        let mut cbm = f64::INFINITY;
        for kd in &k_band_data {
            vbm = vbm.max(kd.eigenvalues_ha[occ - 1]);
            cbm = cbm.min(kd.eigenvalues_ha[occ]);
        }
        if cbm - vbm <= 1e-6 {
            return Err(ScfError::NonInsulating {
                gap_hartree: cbm - vbm,
                required_hartree: 1e-6,
            });
        }
        Some(vbm)
    } else {
        None
    };

    // 7. Evaluate CRTA tensors across all requested (T, mu) points.
    let hermite_grid = match options.quadrature {
        TransportQuadrature::Direct => None,
        TransportQuadrature::TricubicHermite { .. } => Some(
            TricubicHermiteGrid::from_uniform_mesh(k_mesh, lattice_columns_bohr, &k_band_data)
                .map_err(numerical)?,
        ),
    };
    let pt_cfg = TransportPointConfig {
        degeneracy_tolerance_ha: options.degeneracy_tolerance_ha,
        thermal_window_kt: options.thermal_window_kt,
        singular_rcond: options.singular_rcond,
        thermal_activity_rel_tol: options.thermal_activity_rel_tol,
    };
    let mut records =
        Vec::with_capacity(options.temperatures_k.len() * options.mu_offsets_ev.len());
    for &temp_k in &options.temperatures_k {
        let kbt_ha = kelvin_to_hartree(temp_k);
        let ref_ha = match options.mu_reference {
            MuReference::Absolute => 0.0,
            MuReference::Vbm => vbm_ha.expect("validated above"),
            MuReference::Fermi => {
                let fermi_status = match options.quadrature {
                    TransportQuadrature::Direct => {
                        solve_direct_fermi_level_status_ha(&k_band_data, nscf.electrons, kbt_ha)
                            .map_err(numerical)?
                    }
                    TransportQuadrature::TricubicHermite { subdivisions } => hermite_grid
                        .as_ref()
                        .expect("built above")
                        .solve_fermi_level_status_ha(nscf.electrons, kbt_ha, subdivisions)
                        .map_err(numerical)?,
                };
                match fermi_status {
                    FermiLevelStatus::Resolved(mu_ha) => mu_ha,
                    FermiLevelStatus::UnresolvedGapPlateau(info) => {
                        return Err(numerical(format!(
                            "at T={temp_k} K: {}",
                            info.format_guidance(options.quadrature.name())
                        )));
                    }
                }
            }
        };
        let ref_ev = ref_ha * HARTREE_IN_EV;
        for &mu_rel_ev in &options.mu_offsets_ev {
            let mu_abs_ha = ref_ha + mu_rel_ev / HARTREE_IN_EV;
            let mu_abs_ev = mu_abs_ha * HARTREE_IN_EV;
            let status = match options.quadrature {
                TransportQuadrature::Direct => {
                    evaluate_transport_point_au(&k_band_data, volume, mu_abs_ha, kbt_ha, pt_cfg)
                        .map_err(numerical)?
                }
                TransportQuadrature::TricubicHermite { subdivisions } => hermite_grid
                    .as_ref()
                    .expect("built above")
                    .evaluate_point_au(
                        &k_band_data,
                        volume,
                        mu_abs_ha,
                        kbt_ha,
                        subdivisions,
                        pt_cfg,
                    )
                    .map_err(numerical)?,
            };
            let outcome = match status {
                PointStatus::Ok(eval) => {
                    let sol = eval.solution;
                    let sigma_over_tau_s_per_m_s = sol
                        .moments
                        .l0
                        .map(|r| r.map(|v| v * SIGMA_OVER_TAU_AU_TO_SI));
                    let seebeck_v_per_k =
                        sol.x_ha.map(|r| r.map(|v| -(HARTREE_IN_EV / temp_k) * v));
                    let kappa_e_over_tau_w_per_m_k_s = sol
                        .schur_k_au
                        .map(|r| r.map(|v| (T_KAPPA_OVER_TAU_AU_TO_SI / temp_k) * v));
                    TransportPointOutcome::Ok(TransportPointTensors {
                        sigma_over_tau_s_per_m_s,
                        seebeck_v_per_k,
                        kappa_e_over_tau_w_per_m_k_s,
                        moments_au: sol.moments,
                        electron_count: eval.electron_count,
                        min_top_headroom_kt: eval.min_top_headroom_kt,
                        l0_min_eigenvalue_au: sol.l0_min_eigenvalue_au,
                        l0_max_eigenvalue_au: sol.l0_max_eigenvalue_au,
                        l0_condition_number: sol.l0_condition_number,
                        l0_solve_rel_residual: sol.l0_solve_rel_residual,
                        schur_max_asymmetry_au: sol.schur_max_asymmetry_au,
                        schur_min_eigenvalue_au: sol.schur_min_eigenvalue_au,
                    })
                }
                PointStatus::InsufficientBands(info) => TransportPointOutcome::InsufficientBands {
                    reason: format_insufficient_bands(&info, mu_abs_ev, temp_k),
                    info,
                },
                PointStatus::UncertifiedTopBandHeadroom(info) => {
                    TransportPointOutcome::UncertifiedTopBandHeadroom {
                        reason: format_uncertified_top_band_headroom(&info, mu_abs_ev, temp_k),
                        info,
                    }
                }
                PointStatus::DegenerateStates(info) => TransportPointOutcome::DegenerateStates {
                    reason: format_degenerate_states(&info, mu_abs_ev, temp_k),
                    info,
                },
                PointStatus::UncertifiedBandCrossing(info) => {
                    TransportPointOutcome::UncertifiedBandCrossing {
                        reason: format_uncertified_crossing(&info, mu_abs_ev, temp_k),
                        info,
                    }
                }
                PointStatus::SingularL0(info) => TransportPointOutcome::SingularL0 {
                    reason: format_singular_l0(&info, mu_abs_ev, temp_k),
                    info,
                },
            };
            records.push(TransportPointRecord {
                temperature_k: temp_k,
                mu_relative_ev: mu_rel_ev,
                mu_absolute_ev: mu_abs_ev,
                mu_absolute_ha: mu_abs_ha,
                reference_energy_ev: ref_ev,
                reference_energy_ha: ref_ha,
                outcome,
            });
        }
    }

    Ok(TransportResult {
        k_mesh,
        k_points: points.len(),
        k_weight_sum,
        bands,
        electrons: nscf.electrons,
        cell_volume_bohr3: volume,
        solver: options.solver,
        eigen_tolerance_ha: options.eigen_tolerance_ha,
        max_residual_ha,
        rms_residual_ha,
        basis_sizes,
        max_velocity_imag_diag_au,
        mu_reference: options.mu_reference,
        quadrature: options.quadrature,
        degeneracy_tolerance_ha: options.degeneracy_tolerance_ha,
        thermal_window_kt: options.thermal_window_kt,
        singular_rcond: options.singular_rcond,
        points: records,
        k_band_data,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uncertified_crossing_formatter_is_distinct_from_confirmed_degeneracy() {
        let uncert = UncertifiedCrossingInfo {
            k_index: 3,
            k_fractional: [0.25, 0.5, 0.75],
            band_start: 1,
            band_end: 2,
            min_gap_lower_bound_ha: -1.0e-6,
            min_gap_upper_bound_ha: 2.0e-5,
            degeneracy_tolerance_ha: 1.0e-5,
            max_activity_upper_bound: 0.9,
            relative_activity_upper_bound: 0.9,
            boxes_evaluated: 4,
            max_depth_reached: 2,
        };
        let msg = format_uncertified_crossing(&uncert, 0.0, 300.0);
        assert!(msg.contains("uncertified band-crossing exclusion"));
        assert!(msg.contains("fail-closed"));
        assert!(msg.contains("boxes_evaluated=4"));
        assert!(msg.contains("max_depth=2"));
        assert!(!msg.contains("transport-significant (near-)degeneracy out of scope"));
    }

    #[test]
    fn uncertified_top_band_formatter_is_distinct_from_insufficient_bands() {
        let uncert = UncertifiedTopBandInfo {
            k_index: 2,
            k_fractional: [0.25, 0.0, 0.0],
            min_top_lower_bound_ha: 0.0189,
            min_top_upper_bound_ha: 0.0191,
            required_energy_ha: 0.0190,
            required_window_kt: 20.0,
            boxes_evaluated: 5,
            max_depth_reached: 2,
        };
        let msg = format_uncertified_top_band_headroom(&uncert, 0.0, 300.0);
        assert!(msg.contains("uncertified top-band thermal headroom"));
        assert!(msg.contains("fail-closed"));
        assert!(msg.contains("boxes_evaluated=5"));
        assert!(msg.contains("max_depth=2"));
        assert!(!msg.contains("insufficient bands for thermal window"));
    }
}

pub mod wannier;
