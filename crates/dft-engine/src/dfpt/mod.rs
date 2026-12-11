//! Native Density Functional Perturbation Theory (DFPT) linear-response
//! lattice dynamics engine for norm-conserving plane-wave insulators (Issue #228).
//!
//! # Phase 1 Scope (Fail-Closed)
//! - Nonmagnetic (spin-unpolarized), fixed integer occupations, strictly insulating
//!   systems (`indirect_gap_ha > min_insulating_gap_ha`).
//! - Pure plane-wave basis, norm-conserving UPF pseudopotentials without NLCC.
//! - Local-density approximation (`LDA-PZ` or `LDA-PW`).
//! - `symmetry = off` (full time-reversal-symmetric k-point mesh; no space-group
//!   irreducible-wedge folding).
//! - Single-grid density (`ecutrho = 4 * ecutwfc`), no DFT+U, no implicit solvation,
//!   no QM/MM or CES embedding, no PW+AO mixed basis, no strain reference, no MPI
//!   (`comm.size() == 1`).
//! - Nonpolar harmonic dynamical matrices (no nonanalytic LO-TO Born-charge /
//!   dielectric correction at `q -> 0`).
//!
//! # Modules
//! - [`kmap`]: Ground-state SCF/NSCF preparation and exact `k`-to-`k+q` Bloch state
//!   mapping with Umklapp vector `G_0 = k + q - wrap(k + q)`.
//! - [`sternheimer`]: Occupied-state gauge projector `P_c^{(k+q)}`, shifted SPD
//!   Sternheimer operator `A_{n,k,q} = H_{k+q} + alpha P_v^{(k+q)} - eps_{n,k}`,
//!   kinetic-energy diagonal preconditioner, preconditioned CG solver with fresh
//!   projected residual and gauge-leakage certification, and dense linear-algebra
//!   oracles for small bases.

pub mod dynmat;
pub mod kmap;
pub mod response;
pub mod sternheimer;

pub use dynmat::{DfptPhononResult, OnsiteForceConstants, QPointDfptResult, run_dfpt_phonons};
pub use response::{ModeResponse, ResponseWorkspace, solve_mode_response};

use crate::{
    Functional, Pw92Prefactor,
    model::{ScfError, ScfOptions, SpeciesPotential},
    phonon::AsrMode,
    refscf::profile::Profile,
};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_mpi::Collective;
use std::collections::BTreeMap;

/// Default self-consistent DFPT potential/density response convergence tolerance
/// in Hartree (`||dV_SCF_out - dV_SCF_in||_rms` / density metric).
pub const DEFAULT_DFPT_SCF_TOLERANCE: f64 = 1.0e-10;

/// Default maximum self-consistent DFPT iterations per `(q, kappa, alpha)` mode.
pub const DEFAULT_DFPT_MAX_ITERATIONS: usize = 100;

/// Default Sternheimer linear-solver residual tolerance (Hartree).
pub const DEFAULT_STERNHEIMER_TOLERANCE: f64 = 1.0e-11;

/// Default maximum preconditioned CG iterations per Sternheimer solve.
pub const DEFAULT_STERNHEIMER_MAX_ITERATIONS: usize = 300;

/// Default ground-state eigenstate residual certification threshold (Hartree)
/// required before running DFPT linear response.
pub const DEFAULT_GROUND_STATE_EIGEN_TOLERANCE: f64 = 1.0e-11;

/// Default minimum insulating band gap (Hartree) required by Phase 1 DFPT.
pub const DEFAULT_MIN_INSULATING_GAP_HA: f64 = 1.0e-4;

/// Default DFPT Anderson/Broyden linear-response mixing parameter.
pub const DEFAULT_DFPT_MIXING_BETA: f64 = 0.7;

/// Default DFPT Anderson/Broyden mixing history length.
pub const DEFAULT_DFPT_MIXING_HISTORY: usize = 8;

/// Tolerance for matching fractional reciprocal coordinates modulo integer
/// reciprocal lattice vectors.
pub const K_MATCH_TOLERANCE: f64 = 1.0e-11;

/// Configuration for native DFPT linear-response phonon calculations.
#[derive(Clone, Debug)]
pub struct DfptSettings {
    /// Requested phonon wavevectors `q` in fractional coordinates of the
    /// primitive reciprocal lattice `B = 2 pi A^-T`.
    pub q_points: Vec<[f64; 3]>,
    /// Ground-state reference SCF profile used when solving the undisplaced crystal.
    pub scf_profile: Profile,
    /// Ground-state eigenpair residual certification tolerance (Hartree).
    /// If the ground-state SCF orbitals do not already satisfy this residual,
    /// fixed-density NSCF polishes them at the converged ground-state density.
    pub ground_state_eigen_tolerance_ha: f64,
    /// Self-consistent DFPT convergence tolerance on the induced density / potential.
    pub scf_tolerance: f64,
    /// Maximum self-consistent DFPT iterations per atomic perturbation `(kappa, alpha)`.
    pub max_iterations: usize,
    /// Preconditioned CG projected-residual tolerance (Hartree) for each Sternheimer solve.
    pub sternheimer_tolerance_ha: f64,
    /// Maximum preconditioned CG iterations per Sternheimer solve.
    pub sternheimer_max_iterations: usize,
    /// Minimum indirect insulating band gap (Hartree) across `{k}` and `{k+q}`.
    pub min_insulating_gap_ha: f64,
    /// Mixing damping parameter `beta in (0, 1]` for self-consistent response mixing.
    pub mixing_beta: f64,
    /// History length `m >= 1` for Anderson/Broyden response mixing.
    pub mixing_history: usize,
    /// Acoustic sum rule enforcement mode applied to the `q = 0` force-constant matrix
    /// for the post-ASR mode set (raw pre-ASR diagnostics and modes are ALWAYS reported).
    pub asr: AsrMode,
    /// Explicit per-species atomic mass overrides in unified atomic mass units (`u` / amu).
    pub mass_overrides_amu: BTreeMap<String, f64>,
}

impl Default for DfptSettings {
    fn default() -> Self {
        Self {
            q_points: vec![[0.0; 3]],
            scf_profile: Profile {
                threshold_ry: 1.0e-12,
                ..Profile::default()
            },
            ground_state_eigen_tolerance_ha: DEFAULT_GROUND_STATE_EIGEN_TOLERANCE,
            scf_tolerance: DEFAULT_DFPT_SCF_TOLERANCE,
            max_iterations: DEFAULT_DFPT_MAX_ITERATIONS,
            sternheimer_tolerance_ha: DEFAULT_STERNHEIMER_TOLERANCE,
            sternheimer_max_iterations: DEFAULT_STERNHEIMER_MAX_ITERATIONS,
            min_insulating_gap_ha: DEFAULT_MIN_INSULATING_GAP_HA,
            mixing_beta: DEFAULT_DFPT_MIXING_BETA,
            mixing_history: DEFAULT_DFPT_MIXING_HISTORY,
            asr: AsrMode::Simple,
            mass_overrides_amu: BTreeMap::new(),
        }
    }
}

impl DfptSettings {
    /// Validate all numerical parameters fail-closed before any SCF or DFPT work.
    pub fn validate(&self) -> Result<(), ScfError> {
        if self.q_points.is_empty() {
            return Err(ScfError::InvalidInput(
                "dfpt: at least one q-point is required",
            ));
        }
        if self.q_points.iter().flatten().any(|q| !q.is_finite()) {
            return Err(ScfError::InvalidInput(
                "dfpt: every q-point coordinate must be finite",
            ));
        }
        self.scf_profile.validate()?;
        if !self.ground_state_eigen_tolerance_ha.is_finite()
            || self.ground_state_eigen_tolerance_ha <= 0.0
        {
            return Err(ScfError::InvalidInput(
                "dfpt: ground_state_eigen_tolerance_ha must be finite and positive",
            ));
        }
        if !self.scf_tolerance.is_finite() || self.scf_tolerance <= 0.0 {
            return Err(ScfError::InvalidInput(
                "dfpt: scf_tolerance must be finite and positive",
            ));
        }
        if self.max_iterations == 0 {
            return Err(ScfError::InvalidInput(
                "dfpt: max_iterations must be at least 1",
            ));
        }
        if !self.sternheimer_tolerance_ha.is_finite() || self.sternheimer_tolerance_ha <= 0.0 {
            return Err(ScfError::InvalidInput(
                "dfpt: sternheimer_tolerance_ha must be finite and positive",
            ));
        }
        if self.sternheimer_max_iterations == 0 {
            return Err(ScfError::InvalidInput(
                "dfpt: sternheimer_max_iterations must be at least 1",
            ));
        }
        if !self.min_insulating_gap_ha.is_finite() || self.min_insulating_gap_ha <= 0.0 {
            return Err(ScfError::InvalidInput(
                "dfpt: min_insulating_gap_ha must be finite and positive",
            ));
        }
        if !self.mixing_beta.is_finite() || self.mixing_beta <= 0.0 || self.mixing_beta > 1.0 {
            return Err(ScfError::InvalidInput(
                "dfpt: mixing_beta must be finite and in (0, 1]",
            ));
        }
        if self.mixing_history == 0 || self.mixing_history > 25 {
            return Err(ScfError::InvalidInput(
                "dfpt: mixing_history must be in 1..=25",
            ));
        }
        if let AsrMode::Iterative {
            max_iterations,
            tolerance,
        } = self.asr
            && (max_iterations == 0 || !tolerance.is_finite() || tolerance <= 0.0)
        {
            return Err(ScfError::InvalidInput(
                "dfpt: iterative ASR requires max_iterations >= 1 and finite positive tolerance",
            ));
        }
        for &mass in self.mass_overrides_amu.values() {
            if !mass.is_finite() || mass <= 0.0 {
                return Err(ScfError::InvalidInput(
                    "dfpt: every mass_overrides_amu entry must be finite and strictly positive",
                ));
            }
        }
        Ok(())
    }
}

/// Return `true` iff every k-point `k` in `points` has a time-reversal partner
/// `-k (mod Z^3)` in `points` with matching integration weight within tolerance.
pub fn is_time_reversal_symmetric(points: &[KPoint]) -> bool {
    let mut wrapped = Vec::with_capacity(points.len());
    for p in points {
        let Ok(w) = dft_geometry::kpoints::wrap_fractional(p.fractional) else {
            return false;
        };
        wrapped.push((w, p.weight));
    }
    for (i, &(ki, wi)) in wrapped.iter().enumerate() {
        let neg = [-ki[0], -ki[1], -ki[2]];
        let Ok(neg_w) = dft_geometry::kpoints::wrap_fractional(neg) else {
            return false;
        };
        let found = wrapped.iter().enumerate().any(|(j, &(kj, wj))| {
            let _ = (i, j);
            let same_k = (0..3).all(|a| {
                let d = kj[a] - neg_w[a];
                (d - d.round()).abs() <= K_MATCH_TOLERANCE
            });
            same_k && (wi - wj).abs() <= 1.0e-12 * wi.abs().max(1.0)
        });
        if !found {
            return false;
        }
    }
    true
}

/// Fail-closed Phase 1 DFPT scope guard.
///
/// Validates that the problem lies strictly inside BAANDI Phase 1 DFPT scope:
/// - serial single-rank CPU (rejects multi-rank MPI communicators),
/// - nonmagnetic, fixed integer even-electron occupations,
/// - pure plane-wave basis, norm-conserving UPF pseudopotentials without NLCC,
/// - LDA-PZ or LDA-PW exchange-correlation only,
/// - `symmetry = off` (`crystal_density_group == false`) and time-reversal-symmetric
///   full k-point mesh,
/// - no DFT+U, solvation, embedding, dual density grid, PW+AO mixed basis, or strain reference,
/// - finite atomic positions, valid species/UPFs, and finite q-points.
pub fn validate_dfpt_scope(
    cell: &Cell,
    atoms: &[Atom],
    potentials: &[SpeciesPotential<'_>],
    options: &ScfOptions,
    k_points: &[KPoint],
    q_points: &[[f64; 3]],
) -> Result<(), ScfError> {
    if crate::parallel::SharedComm::active().is_some_and(|comm| comm.size() > 1) {
        return Err(ScfError::InvalidInput(
            "dfpt (Phase 1): multi-rank MPI is out of Phase 1 scope; run serial single-rank CPU",
        ));
    }
    if !cell.volume_bohr3().is_finite() || cell.volume_bohr3() <= 0.0 {
        return Err(ScfError::InvalidInput(
            "dfpt: cell volume must be finite and positive",
        ));
    }
    if atoms.is_empty() {
        return Err(ScfError::InvalidInput("dfpt: atom list must not be empty"));
    }
    if potentials.is_empty() {
        return Err(ScfError::InvalidInput(
            "dfpt: at least one species pseudopotential is required",
        ));
    }
    if k_points.is_empty() {
        return Err(ScfError::InvalidInput(
            "dfpt: at least one k-point is required",
        ));
    }
    dft_geometry::kpoints::validate(k_points).map_err(|_| {
        ScfError::InvalidInput("dfpt: invalid k-point coordinates or unnormalized weights")
    })?;
    if !is_time_reversal_symmetric(k_points) {
        return Err(ScfError::InvalidInput(
            "dfpt (Phase 1): k-point mesh must be time-reversal symmetric (for every k, -k mod Z^3 must be present with equal weight)",
        ));
    }
    if q_points.is_empty() {
        return Err(ScfError::InvalidInput(
            "dfpt: at least one q-point is required",
        ));
    }
    if q_points.iter().flatten().any(|q| !q.is_finite()) {
        return Err(ScfError::InvalidInput(
            "dfpt: every q-point coordinate must be finite",
        ));
    }
    if crate::refscf::uspp::active(potentials)? {
        return Err(ScfError::InvalidInput(
            "dfpt (Phase 1): USPP/PAW pseudopotentials are out of Phase 1 scope; use norm-conserving UPFs",
        ));
    }
    if potentials
        .iter()
        .any(|p| p.potential.core_density().is_some())
    {
        return Err(ScfError::InvalidInput(
            "dfpt (Phase 1): nonlinear core correction (NLCC) is out of Phase 1 scope",
        ));
    }
    if !matches!(options.functional, Functional::LdaPz | Functional::LdaPw) {
        return Err(ScfError::InvalidInput(
            "dfpt (Phase 1): only LDA-PZ and LDA-PW exchange-correlation functionals are supported in Phase 1",
        ));
    }
    if options.pw92_prefactor != Pw92Prefactor::Modified {
        return Err(ScfError::InvalidInput(
            "dfpt (Phase 1): original PW92 prefactor is only for PBE and unsupported in Phase 1 LDA DFPT",
        ));
    }
    if options.crystal_density_group {
        return Err(ScfError::InvalidInput(
            "dfpt (Phase 1): crystal symmetry must be off (symmetry.mode = \"off\")",
        ));
    }
    if options.hubbard.is_some() {
        return Err(ScfError::InvalidInput(
            "dfpt (Phase 1): DFT+U is out of Phase 1 scope",
        ));
    }
    if options.starting_magnetization.is_some() {
        return Err(ScfError::InvalidInput(
            "dfpt (Phase 1): spin-polarized / magnetic calculations are out of Phase 1 scope",
        ));
    }
    if options.solvation.is_some() {
        return Err(ScfError::InvalidInput(
            "dfpt (Phase 1): implicit solvation is out of Phase 1 scope",
        ));
    }
    if options.embedding.is_some() {
        return Err(ScfError::InvalidInput(
            "dfpt (Phase 1): QM/MM and CES embedding are out of Phase 1 scope",
        ));
    }
    if options.mixed_basis.is_some() {
        return Err(ScfError::InvalidInput(
            "dfpt (Phase 1): PW+AO mixed basis is out of Phase 1 scope; use pure plane-wave NC DFT",
        ));
    }
    if options.dual_grid_active() {
        return Err(ScfError::InvalidInput(
            "dfpt (Phase 1): dual density grids are out of Phase 1 scope",
        ));
    }
    if options.strain_reference.is_some() {
        return Err(ScfError::InvalidInput(
            "dfpt (Phase 1): frozen-Miller strain reference is out of Phase 1 scope",
        ));
    }
    if !options.cutoff_hartree.is_finite() || options.cutoff_hartree <= 0.0 {
        return Err(ScfError::InvalidInput(
            "dfpt: cutoff_hartree must be finite and positive",
        ));
    }

    for (i, p) in potentials.iter().enumerate() {
        if potentials[..i].iter().any(|q| q.label == p.label) {
            return Err(ScfError::InvalidInput(
                "dfpt: duplicate species label in potentials",
            ));
        }
        if !options.allow_functional_override
            && !options.functional.matches_upf(p.potential.functional())
        {
            return Err(ScfError::InvalidInput(
                "dfpt: pseudopotential functional does not match options.functional",
            ));
        }
    }

    let mut electrons = 0.0_f64;
    for atom in atoms {
        if atom.fractional_position.iter().any(|x| !x.is_finite()) {
            return Err(ScfError::NonFinite);
        }
        let pot =
            potentials
                .iter()
                .find(|p| p.label == atom.species)
                .ok_or(ScfError::InvalidInput(
                    "dfpt: atom references unknown species",
                ))?;
        electrons += pot.potential.z_valence();
    }
    if !electrons.is_finite()
        || electrons <= 0.0
        || (electrons - electrons.round()).abs() > 1.0e-10
        || electrons > usize::MAX as f64
        || !(electrons.round() as usize).is_multiple_of(2)
    {
        return Err(ScfError::InvalidInput(
            "dfpt (Phase 1): spin-unpolarized fixed integer occupations require a positive even valence electron count",
        ));
    }
    Ok(())
}
