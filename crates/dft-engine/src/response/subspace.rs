//! R4a (`docs/roadmap/rpa-crpa-plan.md` 2.8, 3.1, 3.6; ADR 0059): atomic-orbital
//! projection onto a band window, Loewdin orthonormalization, subspace weights
//! `p_mk`, projected populations and Wigner-Seitz real-space hoppings `H(R)`.
//!
//! Pipeline: fixed-density NSCF on a full Gamma-centered `N_1 x N_2 x N_3` k
//! mesh (`refscf::nscf`, every band residual-certified), atomic trial orbitals
//! built from UPF `PSWFC` radial wavefunctions with the same Fourier/phase
//! conventions as `refstart`, projection and Loewdin orthonormalization via
//! `dft_response::subspace::project_k`, and Fourier transform to `H(R)`.
//!
//! R4A-PROJECTORS slice 1 (`docs/roadmap/crpa-r4-design.md` sections 3, 7):
//! one projection per collinear spin channel (same orbitals and window rule,
//! independent gauges); Fermi-Dirac ground states re-solve the Fermi level on
//! the NSCF mesh with the SCF smearing and use it as the window reference
//! (insulators keep the VBM reference and their arithmetic); Marzari-
//! Vanderbilt spreads and centers of the Loewdin functions with automatic B1
//! shells; optional real-space functions on a box of the BvK supercell; the
//! typed handoff [`SubspaceResult::correlated_subspace`].
use super::{gather, invalid, numerical};
use crate::{
    model::ScfError,
    refscf::nscf::{BandOptions, BandSolver, NoStore, NscfResult, nscf_bands_with},
    refstart::StartInput,
};
use dft_basis::PlaneWaveBasis;
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_mpi::Collective;
use dft_numerics::linalg::ComplexMatrix;
use dft_physics::data::{Array3, Complex64};
use dft_physics::occupations::{Constraint, FermiDirac, Layout};
use dft_response::subspace::{
    ChannelGauge, CorrelatedSubspaceParts, KProjection, OrbitalLabel, build_real_space_hamiltonian,
    disentangle_frozen_window, embed_gauge, project_k, projected_populations,
    raw_overlap_all_bands,
};
pub use dft_response::subspace::{
    CorrelatedSubspace, DEFAULT_DISENTANGLE_MAX_ITER, DEFAULT_DISENTANGLE_MIX,
    DEFAULT_DISENTANGLE_TOL, DEFAULT_SINGULAR_TOLERANCE, DisentangleOptions, DisentangleReport,
    GaugeKind, RealSpaceHamiltonian, ReferenceKind,
};
use dft_response::wannier::{SpreadReport, evaluate_spreads, find_bvector_shells, mesh_neighbors};
use dft_response::wfgrid::{BlochSet, wannier_on_box};
pub use dft_response::wfgrid::{GridBox, WannierGrid};
use dft_upf::{
    AtomicWavefunction, Pseudopotential,
    radial::{RadialEvenRule, projector_transform_with_rule, real_spherical_harmonic},
};
use std::collections::BTreeMap;
use std::f64::consts::PI;

/// Band window selection for subspace projection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BandWindow {
    /// Energy window `[min_ha, max_ha]` relative to the reference energy
    /// (insulator VBM across the mesh and channels, or the Fermi level of a
    /// Fermi-Dirac ground state; Ha).
    EnergyRelative { min_ha: f64, max_ha: f64 },
    /// Explicit 0-based inclusive band index range `first..=last`.
    BandRange { first: usize, last: usize },
    /// All solved bands.
    All,
}

/// One atomic-orbital projection selector (expanded into concrete [`TrialOrbital`]s).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectionSelector {
    /// Species label as declared in `[system.atoms]` / `[pseudopotentials]`.
    pub species: String,
    /// Optional 0-based indices into `atoms` (must match `species`); `None` selects
    /// every atom of `species` in input order.
    pub atoms: Option<Vec<usize>>,
    /// Optional angular momentum filter `l in 0..=3`. When `orbitals` is empty,
    /// expands all `2l + 1` real harmonics in Wannier90 standard order.
    pub l: Option<usize>,
    /// Optional UPF `PP_CHI` channel label (e.g. `"3D"`, `"2S"`) to disambiguate
    /// multiple radial shells of the same `l`.
    pub channel: Option<String>,
    /// Orbital names or shorthands (e.g. `["dxy", "dyz", "dxz"]`, `["t2g"]`,
    /// `["sp3"]`, `["s", "p"]`). Empty requires `l` to be set.
    pub orbitals: Vec<String>,
}

/// One term `(channel_index, l, m, coefficient)` of a normalized trial orbital
/// on a single atom.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrbitalTerm {
    /// Index into `Pseudopotential::atomic_wavefunctions()`.
    pub channel_index: usize,
    pub l: usize,
    pub m: isize,
    pub coeff: f64,
}

/// One resolved trial orbital in the subspace basis.
#[derive(Clone, Debug)]
pub struct TrialOrbital {
    pub index: usize,
    pub atom_index: usize,
    pub species: String,
    pub position_fractional: [f64; 3],
    pub position_cartesian_bohr: [f64; 3],
    pub orbital_name: String,
    pub channel_labels: Vec<String>,
    pub l_values: Vec<usize>,
    pub terms: Vec<OrbitalTerm>,
}

/// Settings for [`subspace_with`] (Hartree atomic units).
#[derive(Clone, Debug)]
pub struct SubspaceOptions {
    pub k_mesh: [usize; 3],
    /// NSCF bands per k; `None` defaults to `max(occupied + 8, occupied + n_orb)`
    /// clamped to the smallest k basis size.
    pub bands: Option<usize>,
    pub solver: BandSolver,
    pub eigen_tolerance: f64,
    pub window: BandWindow,
    /// Optional inner frozen window (same energy reference as `window`). When
    /// `Some`, SMV disentanglement preserves all bands inside the frozen window
    /// before Loewdin gauge smoothing; `None` keeps the one-shot Loewdin path.
    pub frozen_window: Option<BandWindow>,
    pub disentangle_max_iter: usize,
    pub disentangle_mix: f64,
    pub disentangle_tol: f64,
    pub projections: Vec<ProjectionSelector>,
    pub singular_tolerance: f64,
    /// Occupations of the ground state (insulator or Fermi-Dirac metal).
    pub occupations: SubspaceOccupations,
    /// Real-space functions on the home cell plus this many cells on each
    /// side (`None`: not evaluated).
    pub function_margin: Option<usize>,
}

impl SubspaceOptions {
    pub fn new(k_mesh: [usize; 3], projections: Vec<ProjectionSelector>) -> Self {
        Self {
            k_mesh,
            bands: None,
            solver: BandSolver::Dense,
            eigen_tolerance: 1e-6,
            window: BandWindow::All,
            frozen_window: None,
            disentangle_max_iter: DEFAULT_DISENTANGLE_MAX_ITER,
            disentangle_mix: DEFAULT_DISENTANGLE_MIX,
            disentangle_tol: DEFAULT_DISENTANGLE_TOL,
            projections,
            singular_tolerance: DEFAULT_SINGULAR_TOLERANCE,
            occupations: SubspaceOccupations::Fixed,
            function_margin: None,
        }
    }
}

/// Occupations of the ground state the subspace is built on. Only strictly
/// monotone occupation functions are representable here (cRPA pairing of
/// the design, section 4.1); a non-monotone scheme (Methfessel-Paxton, cold)
/// has no variant and is rejected by the input layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SubspaceOccupations {
    /// Insulator: integer filling per channel from the electron count; the
    /// window reference is the valence-band maximum.
    Fixed,
    /// Fermi-Dirac with the SCF smearing `theta_ha`, re-solved for the
    /// electron count on the NSCF mesh (`dft_physics::occupations`); the
    /// window reference is the Fermi level.
    FermiDirac { theta_ha: f64 },
}

/// Largest Fermi-Dirac occupation fraction accepted in the highest solved
/// band (more means electrons in unsolved bands: raise `bands`).
pub const FERMI_EDGE_TOLERANCE: f64 = 1e-8;
/// Largest `N_k * grid points` for which the real-space functions are also
/// checked on the full BvK supercell (norm and `M^0(G = 0)`).
pub const FUNCTION_CHECK_MAX_POINTS: usize = 1 << 22;

/// Checks of the real-space functions of one channel.
#[derive(Clone, Debug)]
pub struct FunctionChecks {
    /// `max_i |integral_BvK |w_i|^2 - 1|` (`None`: supercell above
    /// [`FUNCTION_CHECK_MAX_POINTS`]).
    pub supercell_norm_defect: Option<f64>,
    /// `max_ij |M^0_ij(G = 0) - delta_ij|` (`None` as above).
    pub m0_defect: Option<f64>,
    /// Norm of each function inside the box (home cell plus margin).
    pub box_norms: Vec<f64>,
    /// Distance between the box centroid and the spread-functional center
    /// of each function (Bohr; finite-difference and box-truncation error).
    pub center_distance_bohr: Vec<f64>,
}

/// One spin channel of a [`SubspaceResult`].
#[derive(Clone, Debug)]
pub struct ChannelResult {
    /// Occupied bands of an insulator channel (`None` for Fermi-Dirac).
    pub occupied: Option<usize>,
    /// NSCF eigenvalues per k (Ha).
    pub eigenvalues: Vec<Vec<f64>>,
    /// Occupation fraction per k and band in `[0, 1]` (no spin factor).
    pub occupations: Vec<Vec<f64>>,
    /// Per-k projection and Loewdin orthonormalization records.
    pub projections: Vec<KProjection>,
    /// Per-orbital raw population summed over all solved occupied bands.
    pub raw_populations_all: Vec<f64>,
    /// Per-orbital raw population summed over occupied bands in the window.
    pub raw_populations_window: Vec<f64>,
    /// Per-orbital Loewdin-orthonormalized population in the window.
    pub lowdin_populations: Vec<f64>,
    /// Electrons in the window `spin_factor sum_k w_k sum_{m in W} f_mk`.
    pub window_electrons: f64,
    /// Worst `orthonormality_defect` across all k-points.
    pub max_orthonormality_defect: f64,
    /// Minimum overlap eigenvalue across all k-points.
    pub min_overlap_eigenvalue: f64,
    /// Mean spilling parameter across all k-points.
    pub mean_spilling: f64,
    /// Real-space tight-binding Hamiltonian `H(R)` on the Wigner-Seitz supercell (Ha).
    pub real_space: RealSpaceHamiltonian,
    /// Maximum `|H_ij(R) - H_ji^*(-R)|` (Ha).
    pub hr_hermiticity_defect: f64,
    /// Marzari-Vanderbilt spreads (Bohr^2) and centers (Bohr) of the
    /// Loewdin functions (automatic B1 shells).
    pub spreads: SpreadReport,
    /// SMV frozen-window disentanglement report (`Some` iff `options.frozen_window` was set).
    pub disentangle: Option<DisentangleReport>,
    /// Real-space functions on the box (when requested).
    pub functions: Option<WannierGrid>,
    pub function_checks: Option<FunctionChecks>,
}

/// Complete R4a subspace projection result.
#[derive(Clone, Debug)]
pub struct SubspaceResult {
    pub k_mesh: [usize; 3],
    pub k_points: Vec<KPoint>,
    /// Bloch vector of the coefficients per k (mesh point wrapped to [-1/2, 1/2)).
    pub k_basis_fractional: Vec<[f64; 3]>,
    pub bands: usize,
    pub electrons: f64,
    /// 2 (one channel) or 1 (two collinear channels).
    pub spin_factor: f64,
    pub reference_kind: ReferenceKind,
    /// VBM (insulator) or Fermi level (Fermi-Dirac), Ha.
    pub reference_energy_ha: f64,
    /// Fermi-Dirac smearing used (Ha).
    pub smearing_ha: Option<f64>,
    /// Occupation fraction of the highest solved band (Fermi-Dirac).
    pub fermi_edge_fraction: Option<f64>,
    /// Insulator band edges over the mesh and channels (Ha).
    pub valence_maximum_ha: Option<f64>,
    pub conduction_minimum_ha: Option<f64>,
    pub max_residual_ha: f64,
    pub basis_sizes: (usize, usize),
    /// FFT grid of the operators (the supplied density grid).
    pub grid_dims: [usize; 3],
    pub orbitals: Vec<TrialOrbital>,
    /// B1 shells used for the spreads and their completeness residual.
    pub b1_shells: usize,
    pub b1_completeness_residual: f64,
    /// One (spin-unpolarized) or two (collinear up, down) channels.
    pub channels: Vec<ChannelResult>,
}

impl SubspaceResult {
    /// The typed cRPA handoff (Loewdin gauge) with a caller-supplied
    /// fingerprint (the CLI's `projector_fingerprint`).
    pub fn correlated_subspace(&self, fingerprint: String) -> Result<CorrelatedSubspace, ScfError> {
        let parts = CorrelatedSubspaceParts {
            mesh: self.k_mesh,
            k_mesh_fractional: self.k_points.iter().map(|p| p.fractional).collect(),
            k_basis_fractional: self.k_basis_fractional.clone(),
            bands: self.bands,
            gauge_kind: GaugeKind::Loewdin,
            reference_kind: self.reference_kind,
            reference_energy_ha: self.reference_energy_ha,
            orbitals: self.orbitals.iter().map(orbital_label).collect(),
            channels: self
                .channels
                .iter()
                .map(|c| ChannelGauge {
                    windows: c
                        .projections
                        .iter()
                        .map(|p| p.window_bands.clone())
                        .collect(),
                    gauges: c.projections.iter().map(|p| p.gauge.clone()).collect(),
                    weights: c
                        .projections
                        .iter()
                        .map(|p| p.band_weights.clone())
                        .collect(),
                    occupations: c.occupations.clone(),
                    centers_bohr: c.spreads.centers_bohr.clone(),
                })
                .collect(),
            fingerprint,
        };
        CorrelatedSubspace::new(parts).map_err(numerical)
    }
}

/// Orbital-table row of a resolved trial orbital (`(l, m)` only for a pure
/// real harmonic).
pub fn orbital_label(o: &TrialOrbital) -> OrbitalLabel {
    let pure = (o.terms.len() == 1).then(|| o.terms[0]);
    OrbitalLabel {
        label: o.orbital_name.clone(),
        atom: Some(o.atom_index),
        l: pure.map(|t| t.l),
        m: pure.map(|t| t.m),
        site_bohr: Some(o.position_cartesian_bohr),
    }
}

/// Full Gamma-centered uniform `n[0] x n[1] x n[2]` k-mesh with equal weights
/// summing to 1.
pub fn gamma_mesh(n: [usize; 3]) -> Result<Vec<KPoint>, ScfError> {
    if n.contains(&0) {
        return Err(invalid("subspace: k_mesh entries must be positive"));
    }
    let total = (n[0] * n[1] * n[2]) as f64;
    let mut points = Vec::with_capacity(n[0] * n[1] * n[2]);
    for i in 0..n[0] {
        for j in 0..n[1] {
            for k in 0..n[2] {
                points.push(KPoint {
                    fractional: [
                        i as f64 / n[0] as f64,
                        j as f64 / n[1] as f64,
                        k as f64 / n[2] as f64,
                    ],
                    weight: 1.0 / total,
                });
            }
        }
    }
    Ok(points)
}

type ExpandedOrbital = (String, Vec<(usize, isize, f64)>);

/// Parse one orbital name or shorthand into `(canonical_name, Vec<(l, m, coeff)>)`.
/// Follows `dft_upf::radial::real_spherical_harmonic` conventions (ADR 0059).
fn expand_orbital_token(token: &str) -> Result<Vec<ExpandedOrbital>, ScfError> {
    let norm = token.trim().to_ascii_lowercase();
    let single = |name: &str, l: usize, m: isize| vec![(name.to_owned(), vec![(l, m, 1.0)])];
    let out = match norm.as_str() {
        "s" => single("s", 0, 0),
        "pz" => single("pz", 1, 0),
        "px" => single("px", 1, 1),
        "py" => single("py", 1, -1),
        "p" => vec![
            ("pz".into(), vec![(1, 0, 1.0)]),
            ("px".into(), vec![(1, 1, 1.0)]),
            ("py".into(), vec![(1, -1, 1.0)]),
        ],
        "dz2" => single("dz2", 2, 0),
        "dxz" => single("dxz", 2, 1),
        "dyz" => single("dyz", 2, -1),
        "dx2-y2" => single("dx2-y2", 2, 2),
        "dxy" => single("dxy", 2, -2),
        "d" => vec![
            ("dz2".into(), vec![(2, 0, 1.0)]),
            ("dxz".into(), vec![(2, 1, 1.0)]),
            ("dyz".into(), vec![(2, -1, 1.0)]),
            ("dx2-y2".into(), vec![(2, 2, 1.0)]),
            ("dxy".into(), vec![(2, -2, 1.0)]),
        ],
        "t2g" => vec![
            ("dxy".into(), vec![(2, -2, 1.0)]),
            ("dyz".into(), vec![(2, -1, 1.0)]),
            ("dxz".into(), vec![(2, 1, 1.0)]),
        ],
        "eg" => vec![
            ("dz2".into(), vec![(2, 0, 1.0)]),
            ("dx2-y2".into(), vec![(2, 2, 1.0)]),
        ],
        "f0" | "fz3" => single("f0", 3, 0),
        "f+1" | "f1" | "fxz2" => single("f+1", 3, 1),
        "f-1" | "fyz2" => single("f-1", 3, -1),
        "f+2" | "f2" | "fz(x2-y2)" => single("f+2", 3, 2),
        "f-2" | "fxyz" => single("f-2", 3, -2),
        "f+3" | "f3" | "fx(x2-3y2)" => single("f+3", 3, 3),
        "f-3" | "fy(3x2-y2)" => single("f-3", 3, -3),
        "f" => vec![
            ("f0".into(), vec![(3, 0, 1.0)]),
            ("f+1".into(), vec![(3, 1, 1.0)]),
            ("f-1".into(), vec![(3, -1, 1.0)]),
            ("f+2".into(), vec![(3, 2, 1.0)]),
            ("f-2".into(), vec![(3, -2, 1.0)]),
            ("f+3".into(), vec![(3, 3, 1.0)]),
            ("f-3".into(), vec![(3, -3, 1.0)]),
        ],
        // Standard Wannier90 tetrahedral sp3 hybrids (normalized to 1).
        "sp3" => vec![
            (
                "sp3-1".into(),
                vec![(0, 0, 0.5), (1, 1, 0.5), (1, -1, 0.5), (1, 0, 0.5)],
            ),
            (
                "sp3-2".into(),
                vec![(0, 0, 0.5), (1, 1, 0.5), (1, -1, -0.5), (1, 0, -0.5)],
            ),
            (
                "sp3-3".into(),
                vec![(0, 0, 0.5), (1, 1, -0.5), (1, -1, 0.5), (1, 0, -0.5)],
            ),
            (
                "sp3-4".into(),
                vec![(0, 0, 0.5), (1, 1, -0.5), (1, -1, -0.5), (1, 0, 0.5)],
            ),
        ],
        _ => {
            return Err(ScfError::Numerical(format!(
                "subspace: unknown orbital specification '{token}'"
            )));
        }
    };
    Ok(out)
}

fn default_shorthand_for_l(l: usize) -> Result<&'static str, ScfError> {
    match l {
        0 => Ok("s"),
        1 => Ok("p"),
        2 => Ok("d"),
        3 => Ok("f"),
        _ => Err(invalid("subspace: angular momentum l must be in 0..=3")),
    }
}

/// Select the UPF `PP_CHI` channel for angular momentum `l` (and optional label).
fn select_channel<'a>(
    species: &str,
    wfcs: &'a [AtomicWavefunction],
    l: usize,
    channel: Option<&str>,
) -> Result<(usize, &'a AtomicWavefunction), ScfError> {
    let matches: Vec<(usize, &AtomicWavefunction)> =
        wfcs.iter().enumerate().filter(|(_, w)| w.l == l).collect();
    if matches.is_empty() {
        return Err(ScfError::Numerical(format!(
            "subspace: pseudopotential for species '{species}' has no PSWFC channel with l = {l}"
        )));
    }
    if let Some(wanted) = channel {
        let wanted_norm = wanted.trim().to_ascii_lowercase();
        let exact: Vec<_> = matches
            .iter()
            .copied()
            .filter(|(_, w)| {
                w.label
                    .as_deref()
                    .is_some_and(|lbl| lbl.trim().to_ascii_lowercase() == wanted_norm)
            })
            .collect();
        if exact.len() == 1 {
            return Ok(exact[0]);
        }
        return Err(ScfError::Numerical(format!(
            "subspace: species '{species}' l = {l} channel '{wanted}' matched {} PSWFC entries",
            exact.len()
        )));
    }
    // Without an explicit channel label, choose the valence channel: highest
    // occupation (breaking ties by taking the last matching entry).
    let best = matches
        .into_iter()
        .max_by(|(idx_a, a), (idx_b, b)| {
            let oa = a.occupation.unwrap_or(0.0);
            let ob = b.occupation.unwrap_or(0.0);
            oa.total_cmp(&ob).then_with(|| idx_a.cmp(idx_b))
        })
        .expect("non-empty matches");
    Ok(best)
}

/// Resolve all [`ProjectionSelector`]s against `atoms` and `potentials` into a
/// deterministic ordered list of [`TrialOrbital`]s.
pub fn resolve_trial_orbitals(
    cell: &Cell,
    atoms: &[Atom],
    potentials: &[crate::SpeciesPotential<'_>],
    selectors: &[ProjectionSelector],
) -> Result<Vec<TrialOrbital>, ScfError> {
    if selectors.is_empty() {
        return Err(invalid(
            "subspace: at least one projection selector is required",
        ));
    }
    let pp_by_species: BTreeMap<&str, &Pseudopotential> =
        potentials.iter().map(|p| (p.label, p.potential)).collect();

    let mut orbitals = Vec::new();
    for sel in selectors {
        let pp = pp_by_species
            .get(sel.species.as_str())
            .copied()
            .ok_or_else(|| {
                ScfError::Numerical(format!(
                    "subspace: unknown species '{}' in projection selector",
                    sel.species
                ))
            })?;
        let wfcs = pp.atomic_wavefunctions().ok_or_else(|| {
            ScfError::Numerical(format!(
                "subspace: pseudopotential for species '{}' has no PP_PSWFC atomic orbitals",
                sel.species
            ))
        })?;

        let atom_indices: Vec<usize> = match &sel.atoms {
            Some(list) => {
                if list.is_empty() {
                    return Err(invalid("subspace: selector atoms list cannot be empty"));
                }
                for &idx in list {
                    let atom = atoms.get(idx).ok_or_else(|| {
                        ScfError::Numerical(format!(
                            "subspace: atom index {idx} out of range (atoms = {})",
                            atoms.len()
                        ))
                    })?;
                    if atom.species != sel.species {
                        return Err(ScfError::Numerical(format!(
                            "subspace: atom {idx} has species '{}', expected '{}'",
                            atom.species, sel.species
                        )));
                    }
                }
                list.clone()
            }
            None => atoms
                .iter()
                .enumerate()
                .filter(|(_, a)| a.species == sel.species)
                .map(|(i, _)| i)
                .collect(),
        };
        if atom_indices.is_empty() {
            return Err(ScfError::Numerical(format!(
                "subspace: no atoms found for species '{}'",
                sel.species
            )));
        }

        let tokens: Vec<String> = if sel.orbitals.is_empty() {
            let l = sel.l.ok_or_else(|| {
                invalid("subspace: projection selector needs either 'l' or 'orbitals'")
            })?;
            vec![default_shorthand_for_l(l)?.to_owned()]
        } else {
            sel.orbitals.clone()
        };

        let mut expanded = Vec::new();
        for tok in &tokens {
            expanded.extend(expand_orbital_token(tok)?);
        }

        // Validate optional `l` filter against expanded orbital terms.
        if let Some(expected_l) = sel.l {
            for (name, terms) in &expanded {
                if terms.iter().any(|(l, _, _)| *l != expected_l) {
                    return Err(ScfError::Numerical(format!(
                        "subspace: orbital '{name}' does not match selector l = {expected_l}"
                    )));
                }
            }
        }

        for atom_index in atom_indices {
            let pos_frac = atoms[atom_index].fractional_position;
            let pos_cart = cell.fractional_to_cartesian_bohr(pos_frac);
            for (name, raw_terms) in &expanded {
                let mut terms = Vec::with_capacity(raw_terms.len());
                let mut channel_labels = Vec::new();
                let mut l_values = Vec::new();
                for &(l, m, coeff) in raw_terms {
                    let (ch_idx, wfc) =
                        select_channel(&sel.species, wfcs, l, sel.channel.as_deref())?;
                    terms.push(OrbitalTerm {
                        channel_index: ch_idx,
                        l,
                        m,
                        coeff,
                    });
                    let lbl = wfc
                        .label
                        .clone()
                        .unwrap_or_else(|| format!("chi{}_l{l}", ch_idx + 1));
                    if !channel_labels.contains(&lbl) {
                        channel_labels.push(lbl);
                    }
                    if !l_values.contains(&l) {
                        l_values.push(l);
                    }
                }
                orbitals.push(TrialOrbital {
                    index: orbitals.len(),
                    atom_index,
                    species: sel.species.clone(),
                    position_fractional: pos_frac,
                    position_cartesian_bohr: pos_cart,
                    orbital_name: name.clone(),
                    channel_labels,
                    l_values,
                    terms,
                });
            }
        }
    }
    Ok(orbitals)
}

/// Normalize a UPF radial wavefunction `chi(r) = r R(r)` on the radial mesh so
/// that `int_0^inf |chi(r)|^2 dr = 1`.
fn normalized_radial(pp: &Pseudopotential, channel_index: usize) -> Result<Vec<f64>, ScfError> {
    let wfc = &pp
        .atomic_wavefunctions()
        .ok_or_else(|| numerical("missing PSWFC"))?[channel_index];
    let sq: Vec<f64> = wfc.radial_times_r.iter().map(|&v| v * v).collect();
    let norm_sq = pp.mesh().integrate(&sq).map_err(numerical)?;
    if !norm_sq.is_finite() || norm_sq <= 1e-16 {
        return Err(numerical(format!(
            "atomic wavefunction channel {} has zero or non-finite radial norm",
            channel_index
        )));
    }
    let inv = 1.0 / norm_sq.sqrt();
    Ok(wfc.radial_times_r.iter().map(|&v| v * inv).collect())
}

/// Evaluate the plane-wave matrix `G(k)` (`N_pw x N_orb`) of all resolved trial
/// atomic orbitals at one k-point basis (ADR 0059 Section 1).
/// Shared between R4a (`subspace_with`) and R4b (Wannier90 `.amn` export).
pub fn build_trial_matrix_at_k(
    basis: &PlaneWaveBasis,
    volume_bohr3: f64,
    potentials: &[crate::SpeciesPotential<'_>],
    orbitals: &[TrialOrbital],
    radial_rule: RadialEvenRule,
) -> Result<ComplexMatrix, ScfError> {
    let n_pw = basis.vectors().len();
    let n_orb = orbitals.len();
    let pp_by_species: BTreeMap<&str, &Pseudopotential> =
        potentials.iter().map(|p| (p.label, p.potential)).collect();

    // Pre-normalize each referenced (species, channel_index) radial wavefunction once.
    let mut radials: BTreeMap<(&str, usize), Vec<f64>> = BTreeMap::new();
    for orb in orbitals {
        let pp = pp_by_species[orb.species.as_str()];
        for t in &orb.terms {
            if let std::collections::btree_map::Entry::Vacant(e) =
                radials.entry((orb.species.as_str(), t.channel_index))
            {
                let chi = normalized_radial(pp, t.channel_index)?;
                e.insert(chi);
            }
        }
    }

    // Cache radial transforms by (species, channel_index, |k+G|^2 bits).
    let inv_sqrt_vol = 1.0 / volume_bohr3.sqrt();
    let mut radial_cache: BTreeMap<(&str, usize, u64), f64> = BTreeMap::new();
    let mut out = ComplexMatrix::zeros(n_pw, n_orb).map_err(numerical)?;

    for (col, orb) in orbitals.iter().enumerate() {
        let pp = pp_by_species[orb.species.as_str()];
        let pos = orb.position_cartesian_bohr;
        for (ig, g) in basis.momenta().iter().enumerate() {
            let angle = g.cartesian[0] * pos[0] + g.cartesian[1] * pos[1] + g.cartesian[2] * pos[2];
            let phase = Complex64::from_polar(1.0, -angle);
            let q2_bits = g.norm_squared.to_bits();
            let q = g.norm_squared.sqrt();
            let mut sum = Complex64::default();
            for term in &orb.terms {
                let r_val = if let Some(&v) =
                    radial_cache.get(&(orb.species.as_str(), term.channel_index, q2_bits))
                {
                    v
                } else {
                    let chi = &radials[&(orb.species.as_str(), term.channel_index)];
                    let v = projector_transform_with_rule(pp.mesh(), term.l, chi, q, radial_rule)
                        .map_err(numerical)?
                        * inv_sqrt_vol;
                    radial_cache.insert((orb.species.as_str(), term.channel_index, q2_bits), v);
                    v
                };
                let y = if g.norm_squared == 0.0 {
                    if term.l == 0 {
                        1.0 / (4.0 * PI).sqrt()
                    } else {
                        0.0
                    }
                } else {
                    real_spherical_harmonic(term.l, term.m, g.cartesian).map_err(numerical)?
                };
                let il = Complex64::new(0.0, -1.0).powu(term.l as u32);
                sum += il * (term.coeff * r_val * y);
            }
            out[(ig, col)] = phase * sum;
        }
    }
    Ok(out)
}

/// Select 0-based ascending window band indices at one k-point.
pub fn select_window_bands(
    eigenvalues: &[f64],
    window: BandWindow,
    reference_ha: f64,
) -> Result<Vec<usize>, ScfError> {
    match window {
        BandWindow::All => Ok((0..eigenvalues.len()).collect()),
        BandWindow::BandRange { first, last } => {
            if first > last || last >= eigenvalues.len() {
                return Err(ScfError::Numerical(format!(
                    "subspace: band_range ({}..={}) out of bounds for {} solved bands",
                    first + 1,
                    last + 1,
                    eigenvalues.len()
                )));
            }
            Ok((first..=last).collect())
        }
        BandWindow::EnergyRelative { min_ha, max_ha } => {
            if !min_ha.is_finite() || !max_ha.is_finite() || min_ha >= max_ha {
                return Err(invalid("subspace: window_ha must satisfy min < max"));
            }
            let lo = reference_ha + min_ha;
            let hi = reference_ha + max_ha;
            Ok(eigenvalues
                .iter()
                .enumerate()
                .filter(|(_, e)| **e >= lo && **e <= hi)
                .map(|(i, _)| i)
                .collect())
        }
    }
}

/// The error of a band window that splits a degenerate group (shared by
/// `subspace` and `crpa`; bands 1-based in the message).
pub(crate) fn window_cut_error(
    what: &str,
    k: usize,
    fractional: [f64; 3],
    energies: &[f64],
    inside: usize,
    outside: usize,
) -> ScfError {
    ScfError::Numerical(format!(
        "{what}: the band window splits a degenerate group at k index {k} ({fractional:?}): band {} (in the window, {:.10} Ha) and band {} (outside, {:.10} Ha) differ by {:.2e} Ha < {:.0e} Ha; the gauge would depend on the eigensolver's arbitrary basis inside the group (results change with the MPI rank count); move the window edge so that every degenerate group lies wholly inside or outside it",
        inside + 1,
        energies[inside],
        outside + 1,
        energies[outside],
        (energies[inside] - energies[outside]).abs(),
        dft_response::crpa::DEGENERACY_TOLERANCE
    ))
}

/// In-process bands belonging to a subspace projection. Not a persistent cache:
/// reuse only with the same Hamiltonian/density, mesh and communicator. Private
/// fields keep the gathered vectors paired with the NSCF that defined the gauge.
#[derive(Debug)]
pub(crate) struct SubspaceBands {
    pub(crate) nscf: NscfResult,
    pub(crate) full_eigenvectors: Vec<Vec<ComplexMatrix>>,
    pub(crate) rank: usize,
    pub(crate) ranks: usize,
}

/// Private collective projection retaining bands for the atomic cRPA operation.
pub(crate) fn subspace_with_bands_on<K: Collective>(
    input: StartInput<'_>,
    density: &[Array3<f64>],
    options: &SubspaceOptions,
    comm: &K,
) -> Result<(SubspaceResult, SubspaceBands), ScfError> {
    let (result, bands) = subspace_impl(input, density, options, comm, true)?;
    Ok((result, bands.expect("requested retained bands")))
}

/// [`subspace_with`] on the registered communicator (or serially).
pub fn subspace(
    input: StartInput<'_>,
    density: &[Array3<f64>],
    options: &SubspaceOptions,
) -> Result<SubspaceResult, ScfError> {
    if let Some(comm) = crate::parallel::SharedComm::active() {
        subspace_with(input, density, options, &comm)
    } else {
        subspace_with(input, density, options, &crate::refscf::metric::Serial)
    }
}

/// Run R4a atomic-orbital subspace projection on a fixed density (collective;
/// arguments identical on every rank). One density: spin-unpolarized (spin
/// factor 2); two densities: collinear up and down, one projection per
/// channel with the same orbitals and window rule (spin factor 1).
pub fn subspace_with<K: Collective>(
    input: StartInput<'_>,
    density: &[Array3<f64>],
    options: &SubspaceOptions,
    comm: &K,
) -> Result<SubspaceResult, ScfError> {
    subspace_impl(input, density, options, comm, false).map(|(result, _)| result)
}

fn subspace_impl<K: Collective>(
    input: StartInput<'_>,
    density: &[Array3<f64>],
    options: &SubspaceOptions,
    comm: &K,
    retain_bands: bool,
) -> Result<(SubspaceResult, Option<SubspaceBands>), ScfError> {
    super::reject_hubbard(
        &input,
        "hubbard: subspace projection is not supported with [hubbard] (no frozen-V_U subspace path)",
    )?;
    let nch = density.len();
    if !(1..=2).contains(&nch) {
        return Err(invalid(
            "subspace: one (unpolarized) or two (collinear) densities",
        ));
    }
    let spin_factor = if nch == 1 { 2.0 } else { 1.0 };
    if let SubspaceOccupations::FermiDirac { theta_ha } = options.occupations
        && (!theta_ha.is_finite() || theta_ha <= 0.0)
    {
        return Err(invalid(
            "subspace: Fermi-Dirac smearing must be positive and finite",
        ));
    }
    if let Some(fw) = options.frozen_window {
        if let BandWindow::EnergyRelative { min_ha, max_ha } = fw
            && (!min_ha.is_finite() || !max_ha.is_finite() || min_ha >= max_ha)
        {
            return Err(invalid("subspace: frozen_window_ha must satisfy min < max"));
        }
        if options.disentangle_max_iter == 0 {
            return Err(invalid("subspace: disentangle_max_iter must be positive"));
        }
        if !options.disentangle_mix.is_finite()
            || options.disentangle_mix <= 0.0
            || options.disentangle_mix > 1.0
        {
            return Err(invalid(
                "subspace: disentangle_mix must be finite and in (0, 1]",
            ));
        }
        if !options.disentangle_tol.is_finite() || options.disentangle_tol <= 0.0 {
            return Err(invalid(
                "subspace: disentangle_tol must be finite and positive",
            ));
        }
    }
    let points = gamma_mesh(options.k_mesh)?;
    let orbitals = resolve_trial_orbitals(
        input.cell,
        input.atoms,
        input.potentials,
        &options.projections,
    )?;
    let n_orb = orbitals.len();
    let cutoff = input.options.cutoff_hartree;
    let mut basis_sizes = (usize::MAX, 0usize);
    for p in &points {
        let b = PlaneWaveBasis::at_k(input.cell, dft_units::Hartree(cutoff), p.fractional)
            .map_err(numerical)?;
        basis_sizes.0 = basis_sizes.0.min(b.vectors().len());
        basis_sizes.1 = basis_sizes.1.max(b.vectors().len());
    }

    // Estimate occupied bands from valence electrons before solving NSCF so
    // default `bands` always covers occupied states plus trial subspace.
    let z_total: f64 = input
        .atoms
        .iter()
        .map(|a| {
            input
                .potentials
                .iter()
                .find(|p| p.label == a.species)
                .map(|p| p.potential.z_valence())
                .ok_or_else(|| invalid("subspace: missing species potential"))
        })
        .collect::<Result<Vec<_>, _>>()?
        .iter()
        .sum();
    let half_est = (z_total / 2.0).ceil() as usize;
    let default_bands = (half_est + n_orb.max(8)).min(basis_sizes.0);
    let bands = options.bands.unwrap_or(default_bands);
    if bands < n_orb {
        return Err(ScfError::Numerical(format!(
            "subspace: requested bands ({bands}) is smaller than trial orbital count ({n_orb})"
        )));
    }
    if bands > basis_sizes.0 {
        return Err(ScfError::Numerical(format!(
            "subspace: requested bands ({bands}) exceeds smallest k-point basis ({})",
            basis_sizes.0
        )));
    }

    let cell = input.cell;
    let potentials = input.potentials;
    let radial_rule = input.options.radial_even_rule;
    let volume = cell.volume_bohr3();
    let band_options = BandOptions::new(bands, options.eigen_tolerance, options.solver);
    let nscf = nscf_bands_with(input, density, &points, band_options, comm, &mut NoStore)?;
    if nscf.channels.len() != nch {
        return Err(numerical("subspace: NSCF channel count"));
    }

    // Occupations, band edges and the window reference.
    let mut occupied: Vec<Option<usize>> = vec![None; nch];
    let mut occupations: Vec<Vec<Vec<f64>>> = Vec::with_capacity(nch);
    let mut vbm = f64::NEG_INFINITY;
    let mut cbm = f64::INFINITY;
    let mut fermi_edge_fraction = None;
    let (reference_kind, reference_energy_ha, smearing_ha) = match options.occupations {
        SubspaceOccupations::Fixed => {
            let counts: Vec<usize> = if nch == 1 {
                let half = nscf.electrons / 2.0;
                if (half - half.round()).abs() > 1e-8 || half.round() < 1.0 {
                    return Err(ScfError::OddElectronCount(nscf.electrons));
                }
                vec![half.round() as usize]
            } else {
                // Electrons per channel from the density (fixed-moment
                // insulators), as the R3 response drivers.
                let mut out = Vec::with_capacity(nch);
                for d in density {
                    let n = d.sum() * volume / d.len() as f64;
                    if (n - n.round()).abs() > 1e-6 || n.round() < 0.0 {
                        return Err(ScfError::OddElectronCount(n));
                    }
                    out.push(n.round() as usize);
                }
                if out.iter().all(|&n| n == 0) {
                    return Err(ScfError::OddElectronCount(0.0));
                }
                out
            };
            for (s, &occ) in counts.iter().enumerate() {
                if bands < occ {
                    return Err(ScfError::InsufficientBands {
                        bands,
                        occupied: occ,
                    });
                }
                for b in &nscf.channels[s] {
                    if occ > 0 {
                        vbm = vbm.max(b.eigenvalues[occ - 1]);
                    }
                    if bands > occ {
                        cbm = cbm.min(b.eigenvalues[occ]);
                    }
                }
                occupied[s] = Some(occ);
                occupations.push(
                    (0..points.len())
                        .map(|_| {
                            let mut f = vec![0.0_f64; bands];
                            for x in f.iter_mut().take(occ) {
                                *x = 1.0;
                            }
                            f
                        })
                        .collect(),
                );
            }
            (ReferenceKind::ValenceMaximum, vbm, None)
        }
        SubspaceOccupations::FermiDirac { theta_ha } => {
            let capacities: &[f64] = if nch == 1 { &[2.0] } else { &[1.0, 1.0] };
            let weights: Vec<f64> = points.iter().map(|p| p.weight).collect();
            let energies: Vec<f64> = nscf
                .channels
                .iter()
                .flat_map(|ch| ch.iter().flat_map(|b| b.eigenvalues.iter().copied()))
                .collect();
            let mut out = vec![0.0_f64; energies.len()];
            let evaluation = FermiDirac::new(theta_ha)
                .evaluate(
                    Layout {
                        capacities,
                        weights: &weights,
                        bands,
                    },
                    &energies,
                    nscf.electrons,
                    Constraint::Total,
                    &mut out,
                )
                .map_err(|e| ScfError::Numerical(format!("subspace: Fermi level: {e}")))?;
            let mu = evaluation.roots[0]
                .ok_or_else(|| numerical("subspace: no Fermi level"))?
                .mu_ha;
            if evaluation.edge_max_fraction > FERMI_EDGE_TOLERANCE {
                return Err(ScfError::Numerical(format!(
                    "subspace: the highest solved band holds an occupation fraction {:.3e} > {FERMI_EDGE_TOLERANCE:.0e}; raise subspace.bands",
                    evaluation.edge_max_fraction
                )));
            }
            fermi_edge_fraction = Some(evaluation.edge_max_fraction);
            for (s, cap) in capacities.iter().enumerate() {
                occupations.push(
                    (0..points.len())
                        .map(|k| {
                            let at = (s * points.len() + k) * bands;
                            out[at..at + bands].iter().map(|f| f / cap).collect()
                        })
                        .collect(),
                );
            }
            (ReferenceKind::FermiLevel, mu, Some(theta_ha))
        }
    };
    let mut max_residual = 0.0_f64;
    for ch in &nscf.channels {
        for b in ch {
            max_residual = b.residuals.iter().copied().fold(max_residual, f64::max);
        }
    }

    // Automatic Marzari-Vanderbilt B1 shells for the spreads.
    let recip_cols = cell.reciprocal_columns_inverse_bohr();
    let recip = std::array::from_fn(|j| [recip_cols[0][j], recip_cols[1][j], recip_cols[2][j]]);
    let bset = find_bvector_shells(recip, options.k_mesh).map_err(numerical)?;
    let neighbors = mesh_neighbors(options.k_mesh, &bset);
    let cols = cell.lattice_columns_bohr();
    let lattice_vectors = std::array::from_fn(|j| [cols[0][j], cols[1][j], cols[2][j]]);
    let millers: Vec<Vec<[i32; 3]>> = nscf
        .bases
        .iter()
        .map(|b| b.vectors().iter().map(|g| g.miller).collect())
        .collect();
    let k_basis_fractional: Vec<[f64; 3]> = nscf.bases.iter().map(|b| b.k_fractional()).collect();

    let mut channels = Vec::with_capacity(nch);
    let mut gathered_channels = Vec::new();
    for (s, spectra) in nscf.channels.iter().enumerate() {
        let occ_s = &occupations[s];
        let mut projections = Vec::with_capacity(points.len());
        let mut raw_all_pop = vec![0.0_f64; n_orb];
        let mut hamiltonians_k = Vec::with_capacity(points.len());
        let mut k_fracs = Vec::with_capacity(points.len());
        let mut k_weights = Vec::with_capacity(points.len());
        let mut eigenvalues_out = Vec::with_capacity(points.len());
        let mut full_evecs = Vec::with_capacity(points.len());
        let mut frozen_bands_all = Vec::with_capacity(points.len());
        let mut window_electrons = 0.0_f64;

        for (k_idx, (spectrum, basis)) in spectra.iter().zip(&nscf.bases).enumerate() {
            let n_pw = basis.vectors().len();
            let full = gather(comm, spectrum, n_pw)?;
            let trial = build_trial_matrix_at_k(basis, volume, potentials, &orbitals, radial_rule)?;
            let window_bands =
                select_window_bands(&spectrum.eigenvalues, options.window, reference_energy_ha)?;
            // A window holding part of a degenerate group makes the gauge
            // depend on the eigensolver's basis inside that group (O(1)
            // under roundoff changes of H, e.g. between MPI rank counts).
            // A window reaching the highest solved band cannot be checked
            // here; `crpa` rejects it (its band above must be solved).
            if let Some(dft_response::crpa::WindowCut::Split { inside, outside }) =
                dft_response::crpa::degenerate_window_cut(
                    &spectrum.eigenvalues,
                    &window_bands,
                    dft_response::crpa::DEGENERACY_TOLERANCE,
                    |_| true,
                )
            {
                return Err(window_cut_error(
                    "subspace",
                    k_idx,
                    points[k_idx].fractional,
                    &spectrum.eigenvalues,
                    inside,
                    outside,
                ));
            }
            if let Some(fw) = options.frozen_window {
                let frozen_bands =
                    select_window_bands(&spectrum.eigenvalues, fw, reference_energy_ha)?;
                if let Some(dft_response::crpa::WindowCut::Split { inside, outside }) =
                    dft_response::crpa::degenerate_window_cut(
                        &spectrum.eigenvalues,
                        &frozen_bands,
                        dft_response::crpa::DEGENERACY_TOLERANCE,
                        |_| true,
                    )
                {
                    return Err(window_cut_error(
                        "subspace frozen_window",
                        k_idx,
                        points[k_idx].fractional,
                        &spectrum.eigenvalues,
                        inside,
                        outside,
                    ));
                }
                frozen_bands_all.push(frozen_bands);
            }
            let proj = project_k(
                &full,
                &spectrum.eigenvalues,
                &trial,
                &window_bands,
                options.singular_tolerance,
            )
            .map_err(|e| {
                let channel = if nch == 2 {
                    format!(", channel {s}")
                } else {
                    String::new()
                };
                ScfError::Numerical(format!(
                    "subspace at k-point {k_idx} ({:?}){channel}: {e}",
                    points[k_idx].fractional
                ))
            })?;

            let raw_all = raw_overlap_all_bands(&full, &trial).map_err(numerical)?;
            let wk = points[k_idx].weight;
            for (m, &f) in occ_s[k_idx].iter().enumerate() {
                if f == 0.0 {
                    continue;
                }
                let w = spin_factor * wk * f;
                for (i, pop) in raw_all_pop.iter_mut().enumerate() {
                    *pop += w * raw_all[(m, i)].norm_sqr();
                }
            }
            for &b in &proj.window_bands {
                window_electrons += spin_factor * wk * occ_s[k_idx][b];
            }
            k_fracs.push(points[k_idx].fractional);
            k_weights.push(wk);
            hamiltonians_k.push(proj.hamiltonian_k.clone());
            eigenvalues_out.push(spectrum.eigenvalues.clone());
            projections.push(proj);
            full_evecs.push(full);
        }

        // Bloch overlaps M(k, b) (used both for opt-in SMV frozen-window
        // disentanglement and for final Marzari-Vanderbilt spread evaluation).
        let (mmn, _) = super::wannier::compute_mmn(&points, &nscf.bases, &full_evecs, &neighbors)?;

        let disentangle = if options.frozen_window.is_some() {
            let window_bands_all: Vec<Vec<usize>> =
                projections.iter().map(|p| p.window_bands.clone()).collect();
            let raw_overlaps_all: Vec<ComplexMatrix> =
                projections.iter().map(|p| p.overlap_raw.clone()).collect();
            let dis_opts = DisentangleOptions {
                max_iter: options.disentangle_max_iter,
                mix: options.disentangle_mix,
                conv_tol: options.disentangle_tol,
                singular_tol: options.singular_tolerance,
            };
            let (dis_projections, report) = disentangle_frozen_window(
                &window_bands_all,
                &frozen_bands_all,
                &raw_overlaps_all,
                &eigenvalues_out,
                &bset,
                &neighbors,
                &mmn,
                dis_opts,
            )
            .map_err(|e| {
                let channel = if nch == 2 {
                    format!(" (channel {s})")
                } else {
                    String::new()
                };
                ScfError::Numerical(format!("subspace disentangle{channel}: {e}"))
            })?;
            projections = dis_projections;
            hamiltonians_k = projections
                .iter()
                .map(|p| p.hamiltonian_k.clone())
                .collect();
            Some(report)
        } else {
            None
        };

        let occ_slices: Vec<&[f64]> = occ_s.iter().map(Vec::as_slice).collect();
        let (raw_populations_window, lowdin_populations) =
            projected_populations(&k_weights, &occ_slices, &projections, spin_factor)
                .map_err(numerical)?;

        let max_orthonormality_defect = projections
            .iter()
            .map(|p| p.orthonormality_defect)
            .fold(0.0_f64, f64::max);
        let min_overlap_eigenvalue = projections
            .iter()
            .map(|p| p.overlap_eigenvalues[0])
            .fold(f64::INFINITY, f64::min);
        let mean_spilling =
            projections.iter().map(|p| p.spilling).sum::<f64>() / (projections.len() as f64);

        let real_space = build_real_space_hamiltonian(
            lattice_vectors,
            options.k_mesh,
            &k_fracs,
            &hamiltonians_k,
        )
        .map_err(numerical)?;
        let hr_hermiticity_defect = real_space.hermiticity_defect();

        // Spreads of the Loewdin functions (gauge on all bands).
        let embedded: Vec<ComplexMatrix> = projections
            .iter()
            .map(|p| embed_gauge(&p.window_bands, &p.gauge, bands))
            .collect::<Result<_, _>>()
            .map_err(numerical)?;
        let spreads = evaluate_spreads(&bset, &neighbors, &mmn, &embedded).map_err(numerical)?;

        let (functions, function_checks) = match options.function_margin {
            None => (None, None),
            Some(margin) => {
                let (grid, checks) = real_space_functions(
                    options.k_mesh,
                    nscf.grid_dims,
                    margin,
                    volume,
                    lattice_vectors,
                    BlochSet {
                        k_basis_fractional: &k_basis_fractional,
                        miller: &millers,
                        coefficients: &full_evecs,
                    },
                    &projections,
                    &spreads,
                )?;
                (Some(grid), Some(checks))
            }
        };

        if retain_bands {
            gathered_channels.push(full_evecs);
        }
        channels.push(ChannelResult {
            occupied: occupied[s],
            eigenvalues: eigenvalues_out,
            occupations: occ_s.clone(),
            projections,
            raw_populations_all: raw_all_pop,
            raw_populations_window,
            lowdin_populations,
            window_electrons,
            max_orthonormality_defect,
            min_overlap_eigenvalue,
            mean_spilling,
            real_space,
            hr_hermiticity_defect,
            spreads,
            disentangle,
            functions,
            function_checks,
        });
    }

    let insulator = reference_kind == ReferenceKind::ValenceMaximum;
    let result = SubspaceResult {
        k_mesh: options.k_mesh,
        k_points: points,
        k_basis_fractional,
        bands,
        electrons: nscf.electrons,
        spin_factor,
        reference_kind,
        reference_energy_ha,
        smearing_ha,
        fermi_edge_fraction,
        valence_maximum_ha: insulator.then_some(vbm),
        conduction_minimum_ha: (insulator && cbm.is_finite()).then_some(cbm),
        max_residual_ha: max_residual,
        basis_sizes,
        grid_dims: nscf.grid_dims,
        orbitals,
        b1_shells: bset.shells,
        b1_completeness_residual: bset.completeness_residual,
        channels,
    };
    Ok((
        result,
        retain_bands.then_some(SubspaceBands {
            nscf,
            full_eigenvectors: gathered_channels,
            rank: comm.rank(),
            ranks: comm.size(),
        }),
    ))
}

/// Real-space functions of one channel on the home cell plus `margin` cells
/// and their checks (supercell norm and `M^0(G = 0)` on small supercells).
#[allow(clippy::too_many_arguments)]
fn real_space_functions(
    mesh: [usize; 3],
    dims: [usize; 3],
    margin: usize,
    volume: f64,
    lattice_vectors: [[f64; 3]; 3],
    bloch: BlochSet<'_>,
    projections: &[KProjection],
    spreads: &SpreadReport,
) -> Result<(WannierGrid, FunctionChecks), ScfError> {
    let windows: Vec<Vec<usize>> = projections.iter().map(|p| p.window_bands.clone()).collect();
    let gauges: Vec<ComplexMatrix> = projections.iter().map(|p| p.gauge.clone()).collect();
    let grid = wannier_on_box(
        mesh,
        volume,
        bloch,
        &windows,
        &gauges,
        GridBox::home_with_margin(mesh, dims, margin),
    )
    .map_err(numerical)?;
    let supercell_points = mesh.iter().product::<usize>() * dims.iter().product::<usize>();
    let (supercell_norm_defect, m0_defect) = if supercell_points <= FUNCTION_CHECK_MAX_POINTS {
        let full = wannier_on_box(
            mesh,
            volume,
            bloch,
            &windows,
            &gauges,
            GridBox::supercell(mesh, dims),
        )
        .map_err(numerical)?;
        let norm = full
            .norms()
            .iter()
            .map(|n| (n - 1.0).abs())
            .fold(0.0_f64, f64::max);
        let o = full.overlap().map_err(numerical)?;
        let mut m0 = 0.0_f64;
        for i in 0..o.rows() {
            for j in 0..o.cols() {
                let t = if i == j { 1.0 } else { 0.0 };
                m0 = m0.max((o[(i, j)] - Complex64::new(t, 0.0)).norm());
            }
        }
        (Some(norm), Some(m0))
    } else {
        (None, None)
    };
    let center_distance_bohr = grid
        .centers_bohr(lattice_vectors)
        .iter()
        .zip(&spreads.centers_bohr)
        .map(|(a, b)| {
            ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
        })
        .collect();
    let checks = FunctionChecks {
        supercell_norm_defect,
        m0_defect,
        box_norms: grid.norms(),
        center_distance_bohr,
    };
    Ok((grid, checks))
}
