//! R4B-CRPA slice 1 (design `docs/roadmap/crpa-r4-design.md`, ADR 0063):
//! constrained RPA on-site tensors of a localized subspace,
//!
//! `U_{ij,kl}(R = 0, i w) = (1/(N_k Omega)) sum_q sum_GG' conj(M^q_ji(G))
//! W_r,GG'(q, i w) M^q_kl(G')`, `W_r = v^1/2 (1 - v^1/2 chi0_r v^1/2)^-1 v^1/2`,
//!
//! and the bare `V_{ij,kl}` (W -> v), Kanamori and Hubbard averages.
//!
//! Pipeline: the [`CorrelatedSubspace`] handoff (R4A, any method) defines the
//! full Gamma-centred mesh, the windows, gauges `U(k)`, weights `p_mk` and
//! occupations; [`crpa_projected`] privately reuses its own projection NSCF.
//! Without that handoff the NSCF is re-run with the subspace's band count on the
//! same mesh and its eigenvalues are checked bit for bit against the
//! subspace's (the gauge applies to the same Bloch vectors; the dense solver
//! is deterministic). For every q of the full mesh (weight 1/N_q, no q
//! symmetry in slice 1): `M^q` on the bare sphere (`E_cut^v`, default the
//! density sphere 4 E_cut) from the window pair densities, chi0_r on the
//! response sphere (`E_cut^chi`, q+G mode) with per-transition weights
//! `s_k c_nm (f_n - f_m)` (left bands f > 0, right bands f < 1; constrained-
//! gap guard), then the contraction of `dft_response::crpa` (one Cholesky
//! per q and frequency; the q = 0 head by `dft_response::coulomb`).
//!
//! MPI level 1 (as R3): units (q, k) of the pair densities and (q, k, band
//! block) of chi0 are dealt round robin with one counter; per q both are
//! reduced by `tree_sum_f64`; the contraction runs replicated on identical
//! bits. One rank is bit-identical to the threads-only run.
use super::{agree, gather, invalid, numerical, subspace::SubspaceBands};
use crate::{
    model::ScfError,
    refscf::nscf::{BandOptions, BandSolver, NoStore, nscf_bands_with},
    refstart::StartInput,
};
use dft_basis::PlaneWaveBasis;
use dft_mpi::Collective;
use dft_numerics::linalg::ComplexMatrix;
use dft_physics::data::Array3;
use dft_physics::hamiltonian::Species;
use dft_response::{
    chi0::Accumulator,
    coulomb::{MeshCell, Q0Scheme},
    crpa::{
        self as core, BandFactor, ContractionStats, FiniteQ, OpticalHead, OpticalQ, Reductions,
        Scheme, WannierPairs, WeightStats,
    },
    frequency::{FrequencyGrid, auto_omega0},
    pair::PairFft,
    subspace::CorrelatedSubspace,
    transitions::{KOrbitals, Transitions, Velocity},
};
use dft_units::Hartree;
use std::collections::HashMap;

/// Core types re-exported for the adapter layer (the CLI does not depend on
/// `dft-response` directly).
pub use dft_response::coulomb::Q0Scheme as Q0;
pub use dft_response::crpa::{Reductions as TensorReductions, Scheme as ConstraintScheme, element};

/// Frequencies of the tensors.
#[derive(Clone, Debug, PartialEq)]
pub enum CrpaFrequencies {
    /// w = 0 only.
    Static,
    /// w = 0 plus `points` mapped Gauss-Legendre nodes (R2 grid); `omega0`
    /// `None` = the R2 rule from the computed spectrum.
    Grid {
        points: usize,
        omega0_hartree: Option<f64>,
    },
}

/// Settings of [`crpa_with`] (Hartree atomic units).
#[derive(Clone, Debug)]
pub struct CrpaOptions {
    pub scheme: Scheme,
    /// Response sphere cutoff `E_cut^chi` (Ha), at most 4 x the wavefunction cutoff.
    pub ecut_chi_hartree: f64,
    /// Bare-tensor sphere `E_cut^v` (Ha); `None` = the density sphere 4 E_cut.
    /// Must be at least `E_cut^chi` (`same` mode: equal).
    pub ecut_bare_hartree: Option<f64>,
    pub frequencies: CrpaFrequencies,
    pub q0: Q0Scheme,
    /// NSCF solver and tolerance: must be those that produced the subspace.
    pub solver: BandSolver,
    pub eigen_tolerance: f64,
    /// Right bands per chi0 transition unit (the MPI work unit).
    pub band_block: usize,
    /// Constrained-gap guard |D| floor (Ha, design 4.3; a numerical zero).
    pub gap_floor_hartree: f64,
    /// Degenerate-group tolerance of the weighted scheme (Ha).
    pub degeneracy_tolerance_hartree: f64,
    /// Occupation floor of the left (occupied-side) band list: a band is a
    /// left band only if its occupation fraction (of the channel maximum, 1)
    /// exceeds this value (R4-SLICE1B, ADR 0063 amendment item 7). A
    /// numerical zero, [`OCCUPATION_FLOOR`] by default; `0` = every band
    /// with `f > 0` (exhaustive). The right (empty-side) list uses the
    /// mirror rule `1 - f > floor` (CRPA-FD-GUARD, 2026-11-30). Inactive for
    /// fixed occupations (f in {0, 1}): the lists and every bit are
    /// unchanged.
    pub occupation_floor: f64,
    /// Fermi-Dirac width theta (Ha) of the delivered occupations, for the
    /// degenerate limit of near-degenerate pairs (`df/de = -f (1 - f) /
    /// theta`, CRPA-FD-GUARD); `None` for fixed occupations (a
    /// near-degenerate pair with fractional occupations then rejects).
    pub fermi_dirac_theta_hartree: Option<f64>,
}

/// Default occupation floor: 1e-12 of the channel maximum occupation. Every
/// neglected transition weight `c (f_n - f_m)` is at most `f_n <= 1e-12`,
/// the guard factor below which columns are already dropped (design 4.3);
/// the per-(k, q) sum of the neglected weights is bounded and recorded
/// ([`CrpaResult::floor_neglected_weight_bound`]).
pub const OCCUPATION_FLOOR: f64 = 1e-12;
impl CrpaOptions {
    pub fn new(ecut_chi_hartree: f64) -> Self {
        Self {
            scheme: Scheme::Weighted,
            ecut_chi_hartree,
            ecut_bare_hartree: None,
            frequencies: CrpaFrequencies::Static,
            q0: Q0Scheme::Madelung,
            solver: BandSolver::Dense,
            eigen_tolerance: 1e-6,
            band_block: 32,
            gap_floor_hartree: 1e-6,
            degeneracy_tolerance_hartree: dft_response::crpa::DEGENERACY_TOLERANCE,
            occupation_floor: OCCUPATION_FLOOR,
            fermi_dirac_theta_hartree: None,
        }
    }
}

/// Per-q diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct CrpaQ {
    pub index: usize,
    /// Mesh q (fractional, [0, 1)).
    pub fractional: [f64; 3],
    pub optical: bool,
    pub response_size: usize,
    pub bare_size: usize,
    pub weights: WeightStats,
    pub contraction: ContractionStats,
    /// q = 0 only: constrained macroscopic tensor and head per frequency.
    pub heads: Vec<OpticalHead>,
    /// q = 0 only: `max |M^0_ij(G = 0) - delta_ij|`.
    pub m0_defect: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct CrpaResult {
    pub scheme: Scheme,
    pub q0: Q0Scheme,
    pub n_orb: usize,
    pub k_mesh: [usize; 3],
    pub k_points: usize,
    pub bands: usize,
    pub electrons: f64,
    pub ecut_chi_hartree: f64,
    pub ecut_bare_hartree: f64,
    pub grid_dims: [usize; 3],
    pub basis_sizes: (usize, usize),
    /// Frequencies of `u` (Ha); entry 0 is w = 0.
    pub frequencies: Vec<f64>,
    pub omega0: Option<f64>,
    /// Bare pair tensor `T[(j i), (k l)]` (Ha).
    pub v: ComplexMatrix,
    /// Screened pair tensors per frequency (Ha).
    pub u: Vec<ComplexMatrix>,
    pub v_reductions: Reductions,
    pub u_reductions: Vec<Reductions>,
    /// Bare head constant of every q0 scheme (label, Ha) (diagnostic).
    pub bare_heads: Vec<(&'static str, f64)>,
    pub q_points: Vec<CrpaQ>,
    pub weights: WeightStats,
    /// `min eig(V - U(0)) / max |eig V|` (>= -1e-12: Loewner order).
    pub loewner_v_u: f64,
    /// `min eig(U(w_{i+1}) - U(w_i))` relative, over the grid (None: static).
    pub loewner_frequency: Option<f64>,
    /// Hermiticity and pair-swap defects of V and U(0) (relative).
    pub v_symmetry: (f64, f64),
    pub u_symmetry: (f64, f64),
    pub m0_defect: f64,
    pub min_pivot: f64,
    pub max_hermiticity: f64,
    pub max_residual: f64,
    pub lowest_direct: f64,
    /// Degenerate band groups (more than one band) over the mesh whose
    /// weights were averaged.
    pub degenerate_groups: usize,
    /// Top-group bands excluded from the right lists, summed over k.
    pub excluded_top_bands: usize,
    pub largest_transition: f64,
    /// Occupation floor used (fraction of the channel maximum).
    pub occupation_floor: f64,
    /// Left bands removed by the floor (`0 < f <= floor`), summed over k.
    pub floor_dropped_bands: usize,
    /// Upper bound, over (k, q), of the neglected weight sum
    /// `sum_{n dropped at k} sum_{m right at k+q} c (f_n - f_m)^+`
    /// `<= (sum_{n dropped at k} f_n) x max_k' (right bands at k')`
    /// (fractions, without `s_k`; `0` when nothing is dropped), and of the
    /// mirror term `(sum_{m below the right list at k} (1 - f_m)) x max_k'
    /// (left bands at k')` (bands with `0 < 1 - f <= floor`, never right
    /// bands).
    pub floor_neglected_weight_bound: f64,
}

/// [`crpa_with`] on the registered communicator (or serially).
pub fn crpa(
    input: StartInput<'_>,
    density: &[Array3<f64>],
    options: &CrpaOptions,
    subspace: &CorrelatedSubspace,
    reference_eigenvalues: Option<&[Vec<f64>]>,
) -> Result<CrpaResult, ScfError> {
    if let Some(comm) = crate::parallel::SharedComm::active() {
        crpa_with(
            input,
            density,
            options,
            subspace,
            reference_eigenvalues,
            &comm,
        )
    } else {
        crpa_with(
            input,
            density,
            options,
            subspace,
            reference_eigenvalues,
            &crate::refscf::metric::Serial,
        )
    }
}

fn mesh_index(n: [usize; 3], fractional: [f64; 3]) -> Result<[usize; 3], ScfError> {
    let mut out = [0; 3];
    for i in 0..3 {
        let x = fractional[i] * n[i] as f64;
        if (x - x.round()).abs() > 1e-9 {
            return Err(numerical("crpa: point is not on the k mesh"));
        }
        out[i] = (x.round() as i64).rem_euclid(n[i] as i64) as usize;
    }
    Ok(out)
}
fn flat(n: [usize; 3], i: [usize; 3]) -> usize {
    (i[0] * n[1] + i[1]) * n[2] + i[2]
}

struct KData {
    miller: Vec<[i32; 3]>,
    momenta: Vec<[f64; 3]>,
    wrapped: [f64; 3],
    radius: f64,
    lo: [i32; 3],
    hi: [i32; 3],
}

fn bounds(miller: &[[i32; 3]]) -> ([i32; 3], [i32; 3]) {
    let mut lo = [i32::MAX; 3];
    let mut hi = [i32::MIN; 3];
    for m in miller {
        for i in 0..3 {
            lo[i] = lo[i].min(m[i]);
            hi[i] = hi[i].max(m[i]);
        }
    }
    (lo, hi)
}

/// Alias guard of the pair products (as R3): every product component and
/// sphere vector must differ by a grid multiple only trivially.
fn alias_free(
    reciprocal: &[[f64; 3]; 3],
    dims: [usize; 3],
    left: &KData,
    right: &KData,
    shift: [i32; 3],
    response: (&[i32; 3], &[i32; 3], f64),
) -> bool {
    let (rlo, rhi, rr) = response;
    let mut range = [(0_i64, 0_i64); 3];
    for i in 0..3 {
        let plo = i64::from(right.lo[i] - shift[i] - left.hi[i]);
        let phi = i64::from(right.hi[i] - shift[i] - left.lo[i]);
        let n = dims[i] as i64;
        let lo = plo - i64::from(rhi[i]);
        let hi = phi - i64::from(rlo[i]);
        range[i] = (
            lo.div_euclid(n) + i64::from(lo.rem_euclid(n) != 0),
            hi.div_euclid(n),
        );
    }
    let reach = left.radius + right.radius + rr;
    for a in range[0].0..=range[0].1 {
        for b in range[1].0..=range[1].1 {
            for c in range[2].0..=range[2].1 {
                if a == 0 && b == 0 && c == 0 {
                    continue;
                }
                let m = [
                    a as f64 * dims[0] as f64,
                    b as f64 * dims[1] as f64,
                    c as f64 * dims[2] as f64,
                ];
                let l: f64 = (0..3)
                    .map(|i| (0..3).map(|j| reciprocal[i][j] * m[j]).sum::<f64>().powi(2))
                    .sum::<f64>()
                    .sqrt();
                if l <= reach * (1. + 1e-12) {
                    return false;
                }
            }
        }
    }
    true
}

/// The bare sphere at q with |q+G| and the rows of the response sphere.
struct Spheres {
    miller: Vec<[i32; 3]>,
    norms: Vec<f64>,
    response_miller: Vec<[i32; 3]>,
    response_rows: Vec<usize>,
    lo: [i32; 3],
    hi: [i32; 3],
    radius: f64,
}
fn spheres(
    cell: &dft_geometry::Cell,
    bare: f64,
    chi: f64,
    q: [f64; 3],
) -> Result<Spheres, ScfError> {
    let reciprocal = cell.reciprocal_columns_inverse_bohr();
    let b = PlaneWaveBasis::at_k(cell, Hartree(bare), q).map_err(numerical)?;
    let miller: Vec<[i32; 3]> = b.vectors().iter().map(|g| g.miller).collect();
    let norms: Vec<f64> = miller
        .iter()
        .map(|m| {
            let f: [f64; 3] = std::array::from_fn(|i| f64::from(m[i]) + q[i]);
            (0..3)
                .map(|i| (0..3).map(|j| reciprocal[i][j] * f[j]).sum::<f64>().powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .collect();
    let index: HashMap<[i32; 3], usize> = miller.iter().enumerate().map(|(i, m)| (*m, i)).collect();
    let r = PlaneWaveBasis::at_k(cell, Hartree(chi), q).map_err(numerical)?;
    let response_miller: Vec<[i32; 3]> = r.vectors().iter().map(|g| g.miller).collect();
    let response_rows = response_miller
        .iter()
        .map(|m| {
            index
                .get(m)
                .copied()
                .ok_or_else(|| numerical("crpa: the response sphere is not inside the bare sphere"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let (lo, hi) = bounds(&miller);
    let radius = norms.iter().copied().fold(0., f64::max);
    Ok(Spheres {
        miller,
        norms,
        response_miller,
        response_rows,
        lo,
        hi,
        radius,
    })
}

/// Constrained RPA tensors; collective (all arguments identical on every rank).
pub fn crpa_with<K: Collective>(
    input: StartInput<'_>,
    density: &[Array3<f64>],
    options: &CrpaOptions,
    subspace: &CorrelatedSubspace,
    reference_eigenvalues: Option<&[Vec<f64>]>,
    comm: &K,
) -> Result<CrpaResult, ScfError> {
    crpa_impl(
        input,
        density,
        options,
        subspace,
        reference_eigenvalues,
        comm,
        None,
    )
}

/// Project atomic orbitals and evaluate cRPA from one immutable input/density.
/// Retained bands never cross the public API: a later call (including one with
/// a changed density) performs its own projection and cannot reuse stale bands.
/// Imported subspaces continue to use [`crpa`].
///
/// ```compile_fail
/// use dft_engine::response::subspace::SubspaceBands;
/// ```
pub fn crpa_projected(
    input: StartInput<'_>,
    density: &[Array3<f64>],
    projection: &super::subspace::SubspaceOptions,
    options: &CrpaOptions,
) -> Result<(super::subspace::SubspaceResult, CrpaResult), ScfError> {
    if let Some(comm) = crate::parallel::SharedComm::active() {
        crpa_projected_with(input, density, projection, options, &comm)
    } else {
        crpa_projected_with(
            input,
            density,
            projection,
            options,
            &crate::refscf::metric::Serial,
        )
    }
}

/// Collective counterpart of [`crpa_projected`]. The same communicator and
/// borrowed Hamiltonian input are used for projection and response.
pub fn crpa_projected_with<K: Collective>(
    input: StartInput<'_>,
    density: &[Array3<f64>],
    projection: &super::subspace::SubspaceOptions,
    options: &CrpaOptions,
    comm: &K,
) -> Result<(super::subspace::SubspaceResult, CrpaResult), ScfError> {
    let (subspace, bands) =
        super::subspace::subspace_with_bands_on(StartInput { ..input }, density, projection, comm)?;
    // The fingerprint is adapter provenance, not a numerical input. The caller
    // can build its output handoff from the returned projection after this call.
    let handoff = subspace.correlated_subspace("private atomic projection".into())?;
    let result = crpa_impl(
        input,
        density,
        options,
        &handoff,
        Some(&subspace.channels[0].eigenvalues),
        comm,
        Some(&bands),
    )?;
    Ok((subspace, result))
}

fn crpa_impl<K: Collective>(
    input: StartInput<'_>,
    density: &[Array3<f64>],
    options: &CrpaOptions,
    subspace: &CorrelatedSubspace,
    reference_eigenvalues: Option<&[Vec<f64>]>,
    comm: &K,
    reused: Option<&SubspaceBands>,
) -> Result<CrpaResult, ScfError> {
    super::reject_hubbard(
        &input,
        "hubbard: cRPA is not supported with [hubbard] (no frozen-V_U response path)",
    )?;
    let cutoff = input.options.cutoff_hartree;
    let chi = options.ecut_chi_hartree;
    // Default bare sphere: the density sphere 4 E_cut, clipped to the
    // largest cutoff whose q+G spheres fit the density grid for every q
    // (set after the NSCF, which fixes the grid).
    let explicit_bare = options.ecut_bare_hartree;
    if !chi.is_finite() || chi <= 0. || chi > 4. * cutoff * (1. + 1e-12) {
        return Err(invalid(
            "crpa: ecut_chi must be positive and at most 4 x the wavefunction cutoff",
        ));
    }
    if let Some(bare) = explicit_bare
        && (!bare.is_finite() || bare < chi || bare > 4. * cutoff * (1. + 1e-12))
    {
        return Err(invalid(
            "crpa: the bare cutoff must lie between ecut_chi and 4 x the wavefunction cutoff",
        ));
    }
    if options.band_block == 0
        || !options.gap_floor_hartree.is_finite()
        || options.gap_floor_hartree <= 0.
        || !options.degeneracy_tolerance_hartree.is_finite()
        || options.degeneracy_tolerance_hartree < 0.
        || !options.occupation_floor.is_finite()
        || !(0. ..1e-3).contains(&options.occupation_floor)
        || options
            .fermi_dirac_theta_hartree
            .is_some_and(|t| !t.is_finite() || t <= 0.)
    {
        return Err(invalid(
            "crpa: band block, gap floor and Fermi-Dirac width must be positive, the occupation floor in [0, 1e-3)",
        ));
    }
    if density.len() != 1 || subspace.channels().len() != 1 {
        return Err(invalid(
            "crpa: slice 1 supports one spin-unpolarized density (collinear spin is R4B slice 2)",
        ));
    }
    let channel = &subspace.channels()[0];
    let n_orb = subspace.n_orb();
    let mesh = subspace.mesh();
    let points = super::rpa::gamma_mesh(mesh);
    let nk = points.len();
    if subspace.nk() != nk
        || subspace
            .k_mesh_fractional()
            .iter()
            .zip(&points)
            .any(|(a, p)| (0..3).any(|i| (a[i] - p.fractional[i]).abs() > 1e-12))
    {
        return Err(invalid(
            "crpa: the subspace mesh is not the canonical Gamma-centred mesh",
        ));
    }
    let bands = subspace.bands();
    let cell = input.cell;
    let volume = cell.volume_bohr3();
    let reciprocal = cell.reciprocal_columns_inverse_bohr();
    let threads = input.options.threads.max(1);
    let (atoms, potentials) = (input.atoms, input.potentials);
    let band_options = BandOptions::new(bands, options.eigen_tolerance, options.solver);
    let fresh_nscf;
    let nscf = if let Some(kept) = reused {
        let n = &kept.nscf;
        if kept.rank != comm.rank()
            || kept.ranks != comm.size()
            || n.solver != options.solver
            || n.tolerance_hartree.to_bits() != options.eigen_tolerance.to_bits()
            || n.channels.len() != 1
            || n.channels[0].len() != nk
            || n.bases.len() != nk
            || n.points.len() != nk
            || n.channels[0].iter().any(|b| b.eigenvalues.len() != bands)
            || n.points
                .iter()
                .zip(&points)
                .any(|(a, b)| a.fractional != b.fractional || a.weight != b.weight)
        {
            return Err(invalid(
                "crpa: retained subspace bands have incompatible solver, tolerance, mesh, band count or communicator",
            ));
        }
        n
    } else {
        fresh_nscf = nscf_bands_with(input, density, &points, band_options, comm, &mut NoStore)?;
        &fresh_nscf
    };
    let spectra = &nscf.channels[0];
    if let Some(reference) = reference_eigenvalues
        && (reference.len() != nk
            || spectra.iter().zip(reference).any(|(s, r)| {
                s.eigenvalues.len() != r.len()
                    || s.eigenvalues
                        .iter()
                        .zip(r)
                        .any(|(a, b)| a.to_bits() != b.to_bits())
            }))
    {
        return Err(numerical(
            "crpa: the NSCF eigenvalues differ from those of the subspace (the gauge would apply to other Bloch vectors; use the subspace's solver and tolerance)",
        ));
    }
    for (k, b) in nscf.bases.iter().enumerate() {
        let w = b.k_fractional();
        let s = subspace.k_basis_fractional()[k];
        if (0..3).any(|i| (w[i] - s[i]).abs() > 1e-12) {
            return Err(numerical(
                "crpa: basis Bloch vectors differ from the subspace's",
            ));
        }
    }
    // Every degenerate group that carries gauge weight must lie wholly inside
    // the window and below the highest solved band: otherwise the Wannier
    // functions depend on the eigensolver's basis inside the group and V, U
    // change by O(1) on it under roundoff changes of H (the MPI rank-count
    // defect of 2026-11-29; see `dft_response::crpa::degenerate_window_cut`).
    // Bands with an exactly zero gauge row (an embedded imported gauge
    // outside its own window) do not enter the tensors.
    for (k, s) in spectra.iter().enumerate() {
        let window = &channel.windows[k];
        let gauge = &channel.gauges[k];
        let carries = |b: usize| {
            window
                .binary_search(&b)
                .is_ok_and(|row| (0..n_orb).any(|i| gauge[(row, i)] != Default::default()))
        };
        match core::degenerate_window_cut(
            &s.eigenvalues,
            window,
            options.degeneracy_tolerance_hartree,
            carries,
        ) {
            None => {}
            Some(core::WindowCut::Split { inside, outside }) => {
                return Err(super::subspace::window_cut_error(
                    "crpa",
                    k,
                    points[k].fractional,
                    &s.eigenvalues,
                    inside,
                    outside,
                ));
            }
            Some(core::WindowCut::ReachesTop { top }) => {
                return Err(ScfError::Numerical(format!(
                    "crpa: the band window at k index {k} contains the highest solved band ({}), so a degenerate group may continue above it; raise the subspace bands",
                    top + 1
                )));
            }
        }
    }
    // Occupations (fractions, no spin factor), monotone in the band index,
    // used as delivered (near-degenerate pairs take the degenerate limit in
    // the transition weights, `core::DegenerateLimit`).
    let occ = &channel.occupations;
    for f in occ {
        if f.len() != bands || f.windows(2).any(|w| w[1] > w[0]) {
            return Err(invalid(
                "crpa: occupations must be non-increasing in the band index",
            ));
        }
    }
    let mut n_left = Vec::with_capacity(nk);
    let mut m_right = Vec::with_capacity(nk);
    for f in occ {
        // Left bands: f above the occupation floor (fixed occupations: the
        // same list as f > 0). Right bands: the mirror rule, 1 - f above
        // the floor (floor 0: f < 1), so that a full band whose f differs
        // from 1 by roundoff (Fermi-Dirac deep states, rank-count dependent)
        // is never a right band.
        let left = f
            .iter()
            .take_while(|x| **x > options.occupation_floor)
            .count();
        let right = f
            .iter()
            .position(|x| 1. - *x > options.occupation_floor)
            .unwrap_or(bands);
        if left == 0 || right == bands {
            return Err(invalid("crpa: no occupied or no empty band at some k"));
        }
        n_left.push(left);
        m_right.push(right);
    }
    // Right bands end below the top degenerate group of the solved bands: a
    // degenerate set cut by the band count would make chi0 depend on the
    // basis inside it (and break time reversal); its solved members are
    // exactly the top group, which is excluded at every k.
    let right_end: Vec<usize> = spectra
        .iter()
        .map(|s| {
            let e = &s.eigenvalues;
            let mut end = bands;
            while end > 1 && e[end - 1] - e[end - 2] < options.degeneracy_tolerance_hartree {
                end -= 1;
            }
            end - 1
        })
        .collect();
    for k in 0..nk {
        if right_end[k] <= m_right[k] {
            return Err(invalid(
                "crpa: too few bands above the occupied ones (raise the subspace bands)",
            ));
        }
        // Left bands stop at the same place (Fermi-Dirac tails there are
        // below the handoff's edge fraction, 1e-8).
        n_left[k] = n_left[k].min(right_end[k]);
    }
    let excluded_top_bands: usize = right_end.iter().map(|&e| bands - e).sum();
    // Floor record: bands with 0 < f <= floor below the right end, and the
    // bound on the weight they would have carried (struct field docs).
    let max_right = (0..nk)
        .map(|k| right_end[k] - m_right[k])
        .max()
        .unwrap_or(0);
    let max_left = n_left.iter().copied().max().unwrap_or(0);
    let mut floor_dropped_bands = 0;
    let mut floor_neglected_weight_bound = 0_f64;
    for k in 0..nk {
        let tail = &occ[k][n_left[k]..right_end[k].max(n_left[k])];
        let dropped: Vec<f64> = tail.iter().copied().filter(|x| *x > 0.).collect();
        floor_dropped_bands += dropped.len();
        floor_neglected_weight_bound =
            floor_neglected_weight_bound.max(dropped.iter().sum::<f64>() * max_right as f64);
        // Mirror: bands with 0 < 1 - f <= floor kept out of the right list.
        let head: f64 = occ[k][..m_right[k]]
            .iter()
            .map(|x| 1. - x)
            .filter(|h| *h > 0.)
            .sum();
        floor_neglected_weight_bound = floor_neglected_weight_bound.max(head * max_left as f64);
    }
    // Weighted scheme: p averaged over degenerate groups (basis-independent
    // inside degenerate eigenspaces, ADR 0063 item 3).
    let mut degenerate_groups = 0;
    let factors: Vec<Vec<BandFactor>> = (0..nk)
        .map(|k| {
            let window = &channel.windows[k];
            let mut p = channel.weights[k].clone();
            degenerate_groups += core::degenerate_group_mean(
                &spectra[k].eigenvalues,
                &mut p,
                options.degeneracy_tolerance_hartree,
            );
            (0..bands)
                .map(|b| BandFactor {
                    occupation: occ[k][b],
                    weight: p[b],
                    in_window: window.binary_search(&b).is_ok(),
                })
                .collect()
        })
        .collect();
    let mut max_residual = 0_f64;
    let (mut direct, mut largest) = (f64::INFINITY, 0_f64);
    for (k, b) in spectra.iter().enumerate() {
        let e = &b.eigenvalues;
        max_residual = b.residuals.iter().copied().fold(max_residual, f64::max);
        direct = direct.min(e[m_right[k]] - e[n_left[k] - 1]);
        largest = largest.max(e[bands - 1] - e[0]);
    }
    let (frequencies, omega0) = match options.frequencies {
        CrpaFrequencies::Static => (vec![0.], None),
        CrpaFrequencies::Grid {
            points,
            omega0_hartree,
        } => {
            let w0 = match omega0_hartree {
                Some(w) => w,
                None => auto_omega0(direct.max(options.gap_floor_hartree), largest)
                    .map_err(numerical)?,
            };
            let grid = FrequencyGrid::mapped_gauss_legendre(points, w0).map_err(numerical)?;
            let mut f = vec![0.];
            f.extend(grid.points);
            (f, Some(w0))
        }
    };
    let nw = frequencies.len();
    let dims = nscf.grid_dims;
    let bare = match explicit_bare {
        Some(b) => b,
        None => {
            // |q+G| of a vector outside the grid box is at least
            // (floor((n_i - 1) / 2) + 1/2) 2 pi / |a_i| for |q_i| <= 1/2.
            let cols = cell.lattice_columns_bohr();
            let safe = (0..3)
                .map(|j| {
                    let a = (0..3).map(|i| cols[i][j].powi(2)).sum::<f64>().sqrt();
                    let c = ((dims[j] - 1) / 2) as f64 + 0.5;
                    0.5 * (c * 2. * std::f64::consts::PI / a).powi(2)
                })
                .fold(f64::INFINITY, f64::min);
            // Margin 1e-9 (R4-SLICE1B): the sphere test admits
            // |q+G|^2/2 <= E (1 + CUTOFF_TOLERANCE = 1e-12) and |q+G|^2 is
            // rounded, so with a 1e-12 margin a vector exactly on the box
            // edge (cubic cell, even grid, q_i = -1/2: |q_i + G_i| = m + 1/2)
            // was admitted and the run failed ("bare sphere does not fit").
            (4. * cutoff).min(safe * (1. - 1e-9))
        }
    };
    if bare < chi {
        return Err(invalid(
            "crpa: ecut_chi exceeds the largest bare sphere the density grid holds at every q (lower ecut_chi_ha)",
        ));
    }
    let kdata: Vec<KData> = nscf
        .bases
        .iter()
        .map(|b| {
            let miller: Vec<[i32; 3]> = b.vectors().iter().map(|g| g.miller).collect();
            let (lo, hi) = bounds(&miller);
            KData {
                momenta: b.momenta().iter().map(|g| g.cartesian).collect(),
                radius: b
                    .momenta()
                    .iter()
                    .map(|g| g.norm_squared.sqrt())
                    .fold(0., f64::max),
                wrapped: b.k_fractional(),
                miller,
                lo,
                hi,
            }
        })
        .collect();
    let basis_sizes = kdata.iter().fold((usize::MAX, 0), |(a, b), k| {
        (a.min(k.miller.len()), b.max(k.miller.len()))
    });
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
    let mesh_cell = MeshCell::new(reciprocal, mesh).map_err(numerical)?;
    let identity = dft_response::coulomb::identity();
    let bare_heads = vec![
        (
            "madelung",
            mesh_cell.madelung_head(&identity).map_err(numerical)?,
        ),
        (
            "mini-bz",
            mesh_cell
                .mini_bz_head(&identity, dft_response::coulomb::FACE_ORDER)
                .map_err(numerical)?,
        ),
        (
            "sphere",
            mesh_cell.sphere_head(&identity).map_err(numerical)?,
        ),
    ];
    let s_k = 2. / (nk as f64 * volume);
    let prefactor = 1. / (nk as f64 * volume);
    let n2 = n_orb * n_orb;
    let zeros = || ComplexMatrix::zeros(n2, n2).map_err(numerical);
    let mut v_total = zeros()?;
    let mut u_total = (0..nw).map(|_| zeros()).collect::<Result<Vec<_>, _>>()?;
    let mut q_points = Vec::with_capacity(nk);
    let mut total_weights = WeightStats::default();
    let (mut min_pivot, mut max_herm, mut m0_defect) = (f64::INFINITY, 0_f64, 0_f64);
    let mut unit = 0_usize;
    let mut weights_scratch = Vec::new();
    let mut delta_scratch = Vec::new();
    let mut limit_columns = Vec::new();
    let mut slope_scratch = Vec::new();
    // All ranks enter these gathers in k order, once, before q work is dealt.
    // Atomic projection already gathered exactly these vectors for its gauge.
    let fresh_full;
    let full = if let Some(kept) = reused {
        &kept.full_eigenvectors[0]
    } else {
        fresh_full = spectra
            .iter()
            .zip(&kdata)
            .map(|(s, k)| gather(comm, s, k.miller.len()))
            .collect::<Result<Vec<_>, _>>()?;
        &fresh_full
    };
    for (qi, qp) in points.iter().enumerate() {
        let q_mesh = mesh_index(mesh, qp.fractional)?;
        let optical = q_mesh == [0; 3];
        let q_wrapped = dft_geometry::kpoints::wrap_fractional(qp.fractional)
            .map_err(|_| numerical("q wrap"))?;
        let sph = spheres(cell, bare, chi, q_wrapped)?;
        for m in &sph.miller {
            dft_basis::FftGridSpec::map_miller(*m, dims)
                .map_err(|_| invalid("crpa: the bare sphere does not fit the density grid"))?;
        }
        if optical && (sph.norms[0] != 0. || sph.response_rows[0] != 0) {
            return Err(numerical("crpa: q = 0 spheres must start with G = 0"));
        }
        let mut fft_bare = PairFft::new(dims, &sph.miller).map_err(numerical)?;
        let mut fft_chi = PairFft::new(dims, &sph.response_miller).map_err(numerical)?;
        let mut pairs = WannierPairs::new(sph.miller.len(), n_orb).map_err(numerical)?;
        let mut acc = Accumulator::new(sph.response_miller.len(), &frequencies, optical, threads)
            .map_err(numerical)?;
        let mut q_weights = WeightStats::default();
        for k in 0..nk {
            let km = mesh_index(mesh, points[k].fractional)?;
            let kq = flat(mesh, std::array::from_fn(|i| (km[i] + q_mesh[i]) % mesh[i]));
            let (left, right) = (&kdata[k], &kdata[kq]);
            let mut shift = [0; 3];
            for i in 0..3 {
                let s = left.wrapped[i] + q_wrapped[i] - right.wrapped[i];
                if (s - s.round()).abs() > 1e-9 {
                    return Err(numerical("crpa: k + q is not on the mesh"));
                }
                shift[i] = s.round() as i32;
            }
            if !alias_free(
                &reciprocal,
                dims,
                left,
                right,
                shift,
                (&sph.lo, &sph.hi, sph.radius),
            ) {
                return Err(invalid(
                    "crpa: the FFT grid cannot hold the pair products without aliasing (lower ecut_bare_ha)",
                ));
            }
            let full_left = &full[k];
            let full_right = &full[kq];
            let right_list: Vec<usize> = (m_right[kq]..right_end[kq]).collect();
            let blocks: Vec<std::ops::Range<usize>> = right_list
                .chunks(options.band_block)
                .map(|c| c[0]..c[c.len() - 1] + 1)
                .collect();
            let pair_unit = unit;
            let mine: Vec<std::ops::Range<usize>> = blocks
                .iter()
                .enumerate()
                .filter(|(i, _)| (unit + 1 + i) % comm.size() == comm.rank())
                .map(|(_, r)| r.clone())
                .collect();
            unit += 1 + blocks.len();
            let local = (|| -> Result<(), ScfError> {
                let lo = KOrbitals {
                    miller: &left.miller,
                    coefficients: full_left,
                    energies: &spectra[k].eigenvalues,
                };
                let ro = KOrbitals {
                    miller: &right.miller,
                    coefficients: full_right,
                    energies: &spectra[kq].eigenvalues,
                };
                if pair_unit % comm.size() == comm.rank() {
                    pairs
                        .add_k(
                            dims,
                            &mut fft_bare,
                            lo,
                            &channel.windows[k],
                            &channel.gauges[k],
                            ro,
                            &channel.windows[kq],
                            &channel.gauges[kq],
                            shift,
                            1. / nk as f64,
                        )
                        .map_err(numerical)?;
                }
                if mine.is_empty() {
                    return Ok(());
                }
                let projectors = if optical {
                    Some(
                        dft_physics::stress::projector_k_gradient(&nscf.bases[k], volume, &species)
                            .map_err(numerical)?,
                    )
                } else {
                    None
                };
                let mut transitions = Transitions::new(dims, lo, n_left[k], &right.miller, shift)
                    .map_err(numerical)?;
                let left_factors = &factors[k][..n_left[k]];
                for block in mine {
                    let velocity = projectors.as_ref().map(|p| Velocity {
                        momenta: &left.momenta,
                        projectors: Some(p),
                    });
                    let b = transitions
                        .block(&mut fft_chi, ro, block.clone(), velocity)
                        .map_err(numerical)?;
                    let limit = core::DegenerateLimit {
                        tolerance: options.degeneracy_tolerance_hartree,
                        theta: options.fermi_dirac_theta_hartree,
                        k_left: k,
                        k_right: kq,
                        right_start: block.start,
                    };
                    core::column_weights(
                        options.scheme,
                        left_factors,
                        &factors[kq][block.clone()],
                        b.delta,
                        s_k,
                        options.gap_floor_hartree,
                        &limit,
                        &mut weights_scratch,
                        &mut delta_scratch,
                        &mut limit_columns,
                        &mut q_weights,
                    )
                    .map_err(|v| {
                        if v.missing_width {
                            return ScfError::Numerical(format!(
                                "crpa: transition k {k} -> k+q {kq} (q index {qi}), bands {} -> {}: near-degenerate states (D = {:.3e} Ha) with fractional occupations need the Fermi-Dirac width for the degenerate limit (CrpaOptions::fermi_dirac_theta_hartree)",
                                v.left + 1,
                                block.start + v.right + 1,
                                v.delta
                            ));
                        }
                        ScfError::Numerical(format!(
                            "crpa: constrained-gap guard: transition k {k} -> k+q {kq} (q index {qi}), bands {} -> {} has weight factor c (f_n - f_m) = {:.3e} (guard 1e-12) and D = e_n - e_m = {:.3e} Ha (a weighted column needs D <= -gap_floor = -{:.1e} Ha) (an entangled metal: use scheme 'band' only for an isolated target, or wait for the disentangled scheme / metallic response)",
                            v.left + 1,
                            block.start + v.right + 1,
                            v.factor,
                            v.delta,
                            options.gap_floor_hartree
                        ))
                    })?;
                    if limit_columns.is_empty() {
                        acc.add_weighted(b.pairs, b.delta, &weights_scratch, b.slopes)
                            .map_err(numerical)?;
                    } else {
                        // Degenerate-limit columns: effective energies, and
                        // no q -> 0 slope (the intraband head of a metal is
                        // not part of slice 1).
                        let slopes = b.slopes.map(|s| {
                            slope_scratch.clear();
                            slope_scratch.extend_from_slice(s);
                            for &c in &limit_columns {
                                slope_scratch[c] = Default::default();
                            }
                            slope_scratch.as_slice()
                        });
                        acc.add_weighted(b.pairs, &delta_scratch, &weights_scratch, slopes)
                            .map_err(numerical)?;
                    }
                }
                Ok(())
            })();
            agree(comm, local)?;
        }
        let chi0 = acc.reduce(comm).map_err(numerical)?;
        let m = pairs.reduce(comm).map_err(numerical)?;
        // Guard statistics summed over ranks (fixed association).
        let mut counts = [0.; 4];
        comm.tree_sum_f64(
            &[
                q_weights.kept as f64,
                q_weights.removed as f64,
                q_weights.dropped as f64,
                q_weights.limit as f64,
            ],
            &mut counts,
        )
        .map_err(numerical)?;
        let mut dropped_max = vec![0.; comm.size()];
        comm.allgatherv_f64(
            &[q_weights.dropped_max_factor],
            &vec![1; comm.size()],
            &mut dropped_max,
        )
        .map_err(numerical)?;
        let q_stats = WeightStats {
            kept: counts[0] as u64,
            removed: counts[1] as u64,
            dropped: counts[2] as u64,
            limit: counts[3] as u64,
            dropped_max_factor: dropped_max.iter().copied().fold(0., f64::max),
        };
        total_weights.merge(&q_stats);
        let (v_q, u_q, stats, heads, defect) = if optical {
            let oq = OpticalQ {
                m: &m,
                bare_norms: &sph.norms,
                response_rows: &sph.response_rows,
                prefactor,
                cell: &mesh_cell,
                scheme: options.q0,
            };
            let core::OpticalTensors { v, u, stats, .. } =
                core::contract_optical(&oq, Some(&chi0)).map_err(numerical)?;
            let heads: Vec<OpticalHead> = u.iter().map(|(_, h)| *h).collect();
            let u: Vec<ComplexMatrix> = u.into_iter().map(|(t, _)| t).collect();
            let d = core::m0_defect(&m, n_orb);
            (v, u, stats, heads, Some(d))
        } else {
            let fq = FiniteQ {
                m: &m,
                bare_norms: &sph.norms,
                response_rows: &sph.response_rows,
            };
            let (mut v, mut u, stats) =
                core::contract_finite(&fq, Some(&chi0)).map_err(numerical)?;
            for t in std::iter::once(&mut v).chain(u.iter_mut()) {
                for z in t.as_mut_slice() {
                    *z *= prefactor;
                }
            }
            (v, u, stats, Vec::new(), None)
        };
        for (t, s) in v_total.as_mut_slice().iter_mut().zip(v_q.as_slice()) {
            *t += s;
        }
        for (ut, uq) in u_total.iter_mut().zip(&u_q) {
            for (t, s) in ut.as_mut_slice().iter_mut().zip(uq.as_slice()) {
                *t += s;
            }
        }
        min_pivot = min_pivot.min(stats.min_pivot);
        max_herm = max_herm.max(stats.hermiticity);
        if let Some(d) = defect {
            m0_defect = m0_defect.max(d);
        }
        q_points.push(CrpaQ {
            index: qi,
            fractional: qp.fractional,
            optical,
            response_size: sph.response_miller.len(),
            bare_size: sph.miller.len(),
            weights: q_stats,
            contraction: stats,
            heads,
            m0_defect: defect,
        });
    }
    let v_reductions = core::reductions(&v_total, n_orb).map_err(numerical)?;
    let u_reductions = u_total
        .iter()
        .map(|u| core::reductions(u, n_orb))
        .collect::<Result<Vec<_>, _>>()
        .map_err(numerical)?;
    let loewner_v_u = core::loewner_margin(&v_total, &u_total[0]).map_err(numerical)?;
    let loewner_frequency = if nw > 1 {
        let mut worst = f64::INFINITY;
        for w in 1..nw {
            worst =
                worst.min(core::loewner_margin(&u_total[w], &u_total[w - 1]).map_err(numerical)?);
        }
        worst = worst.min(core::loewner_margin(&v_total, &u_total[nw - 1]).map_err(numerical)?);
        Some(worst)
    } else {
        None
    };
    Ok(CrpaResult {
        scheme: options.scheme,
        q0: options.q0,
        n_orb,
        k_mesh: mesh,
        k_points: nk,
        bands,
        electrons: nscf.electrons,
        ecut_chi_hartree: chi,
        ecut_bare_hartree: bare,
        grid_dims: dims,
        basis_sizes,
        frequencies,
        omega0,
        v_symmetry: core::symmetry_defects(&v_total, n_orb),
        u_symmetry: core::symmetry_defects(&u_total[0], n_orb),
        v: v_total,
        u: u_total,
        v_reductions,
        u_reductions,
        bare_heads,
        q_points,
        weights: total_weights,
        loewner_v_u,
        loewner_frequency,
        m0_defect,
        min_pivot,
        max_hermiticity: max_herm,
        max_residual,
        lowest_direct: direct,
        degenerate_groups,
        excluded_top_bands,
        occupation_floor: options.occupation_floor,
        floor_dropped_bands,
        floor_neglected_weight_bound,
        largest_transition: largest,
    })
}
