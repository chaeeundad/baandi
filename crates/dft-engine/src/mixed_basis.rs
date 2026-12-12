//! Isolated Track A PW + AO mixed-basis SCF & analytic force driver (ADR 0065).
//!
//! Dispatched strictly on opt-in `ScfOptions::mixed_basis.is_some()` from
//! `refscf::api::run_request` and `forces::forces`. Pure-PW hot paths and
//! `EnergyAudit` remain completely untouched.

use crate::{
    ElectronicState, ForceResult, ForceState, Functional, ScfError, ScfOptions, ScfOutcome,
    ScfResult, SpeciesPotential,
    energy::{EnergyAudit, core_ledger, local_energy},
    force_identity::{ModelDescription, OccupationIdentity},
    model::{
        AtomicStartReport, FixedPointCertificate, IterationRecord, KPointSolution, PhaseTimings,
        StartDensity, ThermodynamicLedger, Verification, VerificationAttempt, VerificationReport,
    },
    refscf::{
        api::{Request, Run},
        broyden::{Broyden, ConditioningDiagnostics, Diagnostics as BroydenDiagnostics},
        density::{DensityPlan, g_squared},
        driver, electronic,
        hubbard::{
            self as ref_hubbard, Hubbard as RefHubbard, HubbardDelivery, HubbardMixing,
            HubbardModel, HubbardOutput, OutputDiagnostics, SiteRecord, VerificationChecks,
            verification_checks as hubbard_verification_checks,
        },
        kept_hx, memory,
        metric::Metric,
        profile::{Preconditioning, Profile, next_ethr_ry},
        record::{SetupTimings, SolveRecord},
        symmetry::{Report as SymmetryReport, Residual as SymmetryResidual},
    },
    refstart::{DensityStartKind, OrbitalStartKind, PbeCore, StartFields, StartInput, StartReport},
};
use dft_basis::{FftGridSpec, PlaneWaveBasis};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_mpi::Collective;
use dft_numerics::{SpherePattern, linalg::ComplexMatrix, pool::WorkerPool};
use dft_physics::{
    data::{Array3, Complex64, Fft3d, FftPlan3d, Hartree},
    density,
    ewald::{self, EwaldOptions, Ion},
    forces as force_terms,
    hamiltonian::{
        Hamiltonian, NonlocalOperator, Species, ionic_local, ionic_local_rows, structure_factor,
    },
    hartree,
    hubbard::{
        self as phys_hubbard, AoChannel, Occupations as HubbardOccupations, ProjectorKind,
        Site as HubbardSite, projectors as hubbard_projectors,
    },
    kinetic,
    mixed_basis::{
        AoEnrichmentMode, MixedBasisError, MixedBasisHamiltonian, MixedBasisKReport,
        MixedBasisRadialCache, MixedBasisReport, MixedBasisSpace, MixedBasisSpecies,
        pulay_stress_at_k_with_extra_v_psi,
    },
    mixed_basis_distributed::{
        DistributedMixedBasisHamiltonian, nonlocal_and_pulay_forces_at_k_distributed,
        nonlocal_expectation_distributed, owned_aug_rows_range, owned_pw_rows_for_grid,
    },
    occupations::{Constraint, Evaluation, FermiDirac, Layout},
    stress as stress_terms,
    symmetry::DensitySymmetrizer,
};
use dft_solvers::{
    EigenSolution,
    mixing::{DensityMixer, LinearMixer, PulayMixer},
    ref_davidson::{Options as RefDavidsonOptions, ReducedPlacement},
};
use std::f64::consts::PI;
use std::time::{Duration, Instant};

// Constrained-spin PW+AO driver (S1a port + S1b public Γ·NC·collinear activation).
mod spin;
// Staged Stage-4b PW+AO DFT+U frozen-Miller stress qualification path (#200).
pub mod hubbard_stress;
pub use hubbard_stress::StagedHubbardStressResult;
// Staged qualification PW+AO DFT+U analytic force wiring (#200, gated pending #78/#208).
pub mod hubbard_forces;
pub use hubbard_forces::{
    StagedHubbardForceOptions, StagedHubbardForceResult, StagedHubbardGaugeSummary,
    StagedHubbardKGaugeDiagnostic, staged_hubbard_forces_for_qualification,
    staged_hubbard_forces_for_qualification_with_options,
};

/// Mixed-basis telemetry and native mixed-basis eigenvectors attached to `ScfResult`
/// and `electronic::Run` when `ScfOptions::mixed_basis` is active.
#[derive(Clone, Debug)]
pub struct MixedBasisResult {
    pub report: MixedBasisReport,
    /// Native orbitals with explicit scalar or up/down channel identity.
    /// Shape validation does not certify orthonormality or a shared spatial basis.
    pub orbitals_mixed: MixedBasisOrbitals,
    /// True when the SCF setup used cross-k `RadialTransformTable` interpolation (`#203`,
    /// permitted for energy-only multi-k `Pswfc` runs without derivatives or `strain_reference`).
    pub used_radial_cache: bool,
}

/// Channel identity of native PW+AO orbitals. Spin channels have capacity one;
/// `Total` is the unpolarized channel (capacity two). No implicit conversion.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MixedBasisChannel {
    Total,
    Up,
    Down,
}

#[derive(Clone, Debug)]
enum OrbitalChannels {
    Unpolarized(Vec<ComplexMatrix>),
    Collinear([Vec<ComplexMatrix>; 2]),
}

/// Native orbitals indexed by channel, then k point, with private validated storage.
///
/// Collinear blocks must have matching retained-space and band dimensions at each
/// k point. This is a storage contract, not evidence that the two channels used
/// the same embedding, or that a spin SCF/force implementation is qualified.
#[derive(Clone, Debug)]
pub struct MixedBasisOrbitals {
    channels: OrbitalChannels,
}

impl MixedBasisOrbitals {
    fn validate_blocks(blocks: &[ComplexMatrix]) -> Result<(), ScfError> {
        if blocks.is_empty()
            || blocks.iter().any(|b| b.cols() == 0 || b.rows() < b.cols())
            || blocks.iter().any(|b| b.cols() != blocks[0].cols())
        {
            return Err(ScfError::InvalidInput(
                "mixed_basis orbitals require nonempty k blocks with a common positive band count within each retained space",
            ));
        }
        if blocks
            .iter()
            .flat_map(|b| b.as_slice())
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(ScfError::NonFinite);
        }
        Ok(())
    }

    pub fn from_unpolarized(blocks: Vec<ComplexMatrix>) -> Result<Self, ScfError> {
        Self::validate_blocks(&blocks)?;
        Ok(Self {
            channels: OrbitalChannels::Unpolarized(blocks),
        })
    }

    pub fn from_collinear(
        up: Vec<ComplexMatrix>,
        down: Vec<ComplexMatrix>,
    ) -> Result<Self, ScfError> {
        Self::validate_blocks(&up)?;
        Self::validate_blocks(&down)?;
        if up.len() != down.len()
            || up
                .iter()
                .zip(&down)
                .any(|(u, d)| u.rows() != d.rows() || u.cols() != d.cols())
        {
            return Err(ScfError::InvalidInput(
                "mixed_basis orbitals require matching up/down k, retained-space and band dimensions",
            ));
        }
        Ok(Self {
            channels: OrbitalChannels::Collinear([up, down]),
        })
    }

    pub fn channel(&self, channel: MixedBasisChannel) -> Option<&[ComplexMatrix]> {
        match (&self.channels, channel) {
            (OrbitalChannels::Unpolarized(blocks), MixedBasisChannel::Total) => Some(blocks),
            (OrbitalChannels::Collinear([up, _]), MixedBasisChannel::Up) => Some(up),
            (OrbitalChannels::Collinear([_, down]), MixedBasisChannel::Down) => Some(down),
            _ => None,
        }
    }

    /// Fail closed when a scalar derivative path receives collinear storage.
    pub fn unpolarized(&self) -> Result<&[ComplexMatrix], ScfError> {
        self.channel(MixedBasisChannel::Total)
            .ok_or(ScfError::InvalidInput(
                "mixed_basis scalar forces/stress cannot consume collinear native orbitals",
            ))
    }
}

/// Space-group density projector and per-map invariance report for PW+AO SCF (`symmetry.mode = "auto"`).
struct MixedBasisSymmetry {
    projector: DensitySymmetrizer,
    report: SymmetryReport,
    volume: f64,
}

impl MixedBasisSymmetry {
    fn new(
        density_basis_aug: &PlaneWaveBasis,
        density_grid_aug: &FftGridSpec,
        ops: &[dft_geometry::symmetry::SymmetryOperation],
        irreducible_k_count: usize,
        volume: f64,
        max_iterations: usize,
    ) -> Result<Self, ScfError> {
        let projector = DensitySymmetrizer::new(density_basis_aug, density_grid_aug, ops)?;
        Ok(Self {
            projector,
            report: SymmetryReport {
                group_order: ops.len(),
                irreducible_k_count,
                channels: 1,
                maps: Vec::with_capacity(max_iterations * 2),
            },
            volume,
        })
    }

    fn check_start(&mut self, density: &Array3<f64>, fft: &mut FftPlan3d) -> Result<(), ScfError> {
        if !self.projector.check_invariant(density, fft)? {
            return Err(ScfError::InvalidInput(
                "symmetry.density: input breaks the selected symmetry; use full mesh",
            ));
        }
        Ok(())
    }

    fn apply(
        &mut self,
        density: &mut Array3<f64>,
        fft: &mut FftPlan3d,
        iteration: usize,
        verification: bool,
    ) -> Result<(), ScfError> {
        let dv = self.volume / density.len() as f64;
        let before = density.clone();
        self.projector.apply(density, fft)?;
        let diff2: f64 = dv
            * before
                .iter()
                .zip(density.iter())
                .map(|(&a, &b)| (a - b) * (a - b))
                .sum::<f64>();
        let rho2: f64 = dv * before.iter().map(|&a| a * a).sum::<f64>();
        let mut again = density.clone();
        self.projector.apply(&mut again, fft)?;
        let post2: f64 = dv
            * again
                .iter()
                .zip(density.iter())
                .map(|(&a, &b)| (a - b) * (a - b))
                .sum::<f64>();
        self.report.maps.push(SymmetryResidual {
            iteration,
            verification,
            norm: diff2.sqrt(),
            pre_projection_relative_norm: if rho2 == 0.0 {
                0.0
            } else {
                (diff2 / rho2).sqrt()
            },
            post_projection_invariance_norm: post2.sqrt(),
        });
        Ok(())
    }
}

fn mb_err(e: MixedBasisError) -> ScfError {
    match e {
        MixedBasisError::InvalidConfig(msg) => ScfError::Numerical(msg),
        other => ScfError::Numerical(other.to_string()),
    }
}

/// Collectively agree a rank-local `Result` across all ranks in `comm` before any
/// subsequent collective call, so a failure on a single rank never leaves peer ranks
/// blocked in `allgatherv_f64` / `tree_sum_f64`.
fn agree_local_result<K: Collective, T>(
    comm: &K,
    local: Result<T, ScfError>,
    context: &'static str,
) -> Result<T, ScfError> {
    if comm.size() <= 1 {
        return local;
    }
    let mut err_count = [0.0_f64];
    comm.tree_sum_f64(&[f64::from(local.is_err())], &mut err_count)
        .map_err(|e| ScfError::Numerical(format!("{context} error agreement: {e}")))?;
    match local {
        Err(e) => Err(e),
        Ok(_) if err_count[0] != 0.0 => Err(ScfError::Numerical(format!(
            "{context} failed on another MPI rank"
        ))),
        Ok(val) => Ok(val),
    }
}

/// Build a plane-wave basis at `cutoff_ha`, honoring frozen-Miller `options.strain_reference`
/// when present (ADR 0033 / S5).
fn basis_at_cutoff(
    options: &ScfOptions,
    cell: &Cell,
    k: [f64; 3],
    cutoff_ha: f64,
) -> Result<PlaneWaveBasis, dft_basis::BasisError> {
    let basis = PlaneWaveBasis::at_k(
        options.strain_reference.as_deref().unwrap_or(cell),
        Hartree(cutoff_ha),
        k,
    )?;
    if let Some(reference) = &options.strain_reference {
        basis.in_cell_with_frozen_density(cell, reference)
    } else {
        Ok(basis)
    }
}

/// Fail-closed Phase 1 compatibility validation for `ScfOptions::mixed_basis` (ADR 0065 §4).
pub(crate) fn validate_request(input: &StartInput<'_>, request: &Request) -> Result<(), ScfError> {
    let Some(cfg) = input.options.mixed_basis.as_deref() else {
        return Ok(());
    };
    cfg.validate(input.options.cutoff_hartree).map_err(mb_err)?;

    if let Some(hub) = input.options.hubbard.as_deref() {
        hub.validate(input.potentials)?;
        if hub.active() && (request.derivatives.forces || request.derivatives.stress) {
            if !matches!(
                input.options.functional,
                Functional::LdaPw | Functional::Pbe
            ) {
                return Err(ScfError::InvalidInput(
                    "mixed_basis + hubbard derivatives support lda-pw and pbe only (lda-pz rejected)",
                ));
            }
            let qualified = matches!(request.policy, Some(electronic::Policy::FermiDirac { .. }))
                && request.symmetry.is_none()
                && !input.options.crystal_density_group
                && !crate::refscf::uspp::active(input.potentials)?
                && input.options.solvation.is_none()
                && input.options.embedding.is_none()
                && input.options.starting_magnetization.is_none()
                && input.options.standard.is_some()
                && input.options.verification == crate::Verification::FixedPoint
                && matches!(
                    hub.projector,
                    ProjectorKind::Atomic | ProjectorKind::OrthoAtomic
                );
            if !qualified {
                let ledger = crate::forces::derivative_ledger_with_hubbard(true);
                let message = crate::forces::require_complete(&ledger)
                    .expect_err("unqualified hubbard derivatives gated");
                return Err(ScfError::Numerical(message));
            }
            if request.derivatives.stress
                && request.derivatives.pulay_assessment
                    == crate::stress::PulayAssessmentMode::CutoffScan
            {
                return Err(ScfError::InvalidInput(
                    "mixed_basis + hubbard stress supports frozen-Miller analytic stress (PulayAssessmentMode::Off) only; cutoff-scan Pulay assessment is not supported",
                ));
            }
        }
    }
    if input.options.starting_magnetization.is_some() {
        return Err(ScfError::InvalidInput(
            "mixed_basis does not support collinear starting_magnetization before spin S1/S2",
        ));
    }
    if input.options.solvation.is_some() {
        return Err(ScfError::InvalidInput(
            "mixed_basis cannot be combined with implicit solvation in Phase 1",
        ));
    }
    if input.options.embedding.is_some() {
        return Err(ScfError::InvalidInput(
            "mixed_basis cannot be combined with electrostatic or CES embedding in Phase 1",
        ));
    }
    if input.options.hubbard.is_some() && request.symmetry.is_some() {
        return Err(ScfError::InvalidInput(
            "mixed_basis + hubbard requires symmetry.mode = \"off\" (DFTU-1)",
        ));
    }
    if input.options.crystal_density_group && request.symmetry.is_none() {
        return Err(ScfError::InvalidInput(
            "symmetry.density_group=crystal requires symmetry.mode=auto",
        ));
    }
    if request.seed.is_some() || request.save_ionic_seed {
        return Err(ScfError::InvalidInput(
            "mixed_basis does not support ionic seeds in Phase 1",
        ));
    }
    if input.options.strain_reference.is_some() && input.options.grid_override.is_none() {
        return Err(ScfError::InvalidInput(
            "mixed_basis strain_reference requires grid_override",
        ));
    }
    if input.options.local_mesh != crate::LocalMesh::Baandi
        || input.options.radial_even_rule != crate::RadialEvenRule::Simpson3_8
    {
        return Err(ScfError::InvalidInput(
            "mixed_basis requires default Baandi/Simpson3_8 radial conventions",
        ));
    }
    if let Some(policy) = &request.policy {
        match policy {
            electronic::Policy::FermiDirac { theta_ha, band_cap } => {
                crate::model::spin::validate_options(input.options, *theta_ha, *band_cap)?;
            }
            electronic::Policy::GrandCanonical { .. }
            | electronic::Policy::SpinGrandCanonical { .. } => {
                return Err(ScfError::InvalidInput(
                    "mixed_basis does not support grand-canonical (fixed chemical potential) occupations in Phase 1",
                ));
            }
            electronic::Policy::FermiDiracCharged { .. } => {
                return Err(ScfError::InvalidInput(
                    "mixed_basis does not support charged Fermi-Dirac occupations in Phase 1",
                ));
            }
            electronic::Policy::FixedSpin(_) => {
                if request.points.len() != 1
                    || request.points[0].fractional.iter().any(|x| x.abs() > 1e-12)
                {
                    return Err(ScfError::InvalidInput(
                        "mixed_basis collinear spin S1 supports Gamma-only single-k calculations; general k-points are deferred",
                    ));
                }
                if request.symmetry.is_some() || input.options.crystal_density_group {
                    return Err(ScfError::InvalidInput(
                        "mixed_basis collinear spin S1 requires symmetry.mode = \"off\"",
                    ));
                }
                if request.derivatives.forces || request.derivatives.stress {
                    return Err(ScfError::InvalidInput(
                        "mixed_basis collinear spin S1 does not support forces or stress",
                    ));
                }
                if input.options.hubbard.is_some() {
                    return Err(ScfError::InvalidInput(
                        "mixed_basis collinear spin S1 does not support [hubbard]",
                    ));
                }
                if input.options.strain_reference.is_some() {
                    return Err(ScfError::InvalidInput(
                        "mixed_basis collinear spin S1 does not support strain_reference",
                    ));
                }
                if !matches!(
                    input.options.functional,
                    Functional::LdaPw | Functional::Pbe
                ) {
                    return Err(ScfError::InvalidInput(
                        "mixed_basis collinear spin S1 supports LDA-PW and PBE only",
                    ));
                }
                if input.options.pw92_prefactor != crate::Pw92Prefactor::Modified {
                    return Err(ScfError::InvalidInput(
                        "mixed_basis collinear spin S1 requires default PW92 prefactor",
                    ));
                }
                if matches!(
                    input.options.mixing,
                    crate::model::Mixing::KerkerPulay { .. }
                ) {
                    return Err(ScfError::InvalidInput(
                        "mixed_basis collinear spin S1 does not implement Kerker mixing",
                    ));
                }
            }
            electronic::Policy::SpinFermiDirac {
                theta_ha,
                constraint: Constraint::FixedMoment(_),
                band_cap,
                ..
            } => {
                crate::model::spin::validate_options(input.options, *theta_ha, *band_cap)?;
                if request.points.len() != 1
                    || request.points[0].fractional.iter().any(|x| x.abs() > 1e-12)
                {
                    return Err(ScfError::InvalidInput(
                        "mixed_basis collinear spin S1 supports Gamma-only single-k calculations; general k-points are deferred",
                    ));
                }
                if request.symmetry.is_some() || input.options.crystal_density_group {
                    return Err(ScfError::InvalidInput(
                        "mixed_basis collinear spin S1 requires symmetry.mode = \"off\"",
                    ));
                }
                if request.derivatives.forces || request.derivatives.stress {
                    return Err(ScfError::InvalidInput(
                        "mixed_basis collinear spin S1 does not support forces or stress",
                    ));
                }
                if input.options.hubbard.is_some() {
                    return Err(ScfError::InvalidInput(
                        "mixed_basis collinear spin S1 does not support [hubbard]",
                    ));
                }
                if input.options.strain_reference.is_some() {
                    return Err(ScfError::InvalidInput(
                        "mixed_basis collinear spin S1 does not support strain_reference",
                    ));
                }
                if !matches!(
                    input.options.functional,
                    Functional::LdaPw | Functional::Pbe
                ) {
                    return Err(ScfError::InvalidInput(
                        "mixed_basis collinear spin S1 supports LDA-PW and PBE only",
                    ));
                }
                if input.options.pw92_prefactor != crate::Pw92Prefactor::Modified {
                    return Err(ScfError::InvalidInput(
                        "mixed_basis collinear spin S1 requires default PW92 prefactor",
                    ));
                }
                if matches!(
                    input.options.mixing,
                    crate::model::Mixing::KerkerPulay { .. }
                ) {
                    return Err(ScfError::InvalidInput(
                        "mixed_basis collinear spin S1 does not implement Kerker mixing",
                    ));
                }
            }
            electronic::Policy::SpinFermiDirac {
                constraint: Constraint::Total,
                ..
            } => {
                return Err(ScfError::InvalidInput(
                    "mixed_basis collinear spin S1 supports fixed spin occupations or Fermi-Dirac fixed total_moment only; free-moment spin is reserved for S2",
                ));
            }
        }
    }
    Ok(())
}

struct PreparedAtoms<'a> {
    positions: Vec<[f64; 3]>,
    mb_species: Vec<MixedBasisSpecies<'a>>,
    ions: Vec<Ion>,
    electrons: f64,
}

fn build_species_and_positions<'a>(
    cell: &Cell,
    atoms: &'a [Atom],
    potentials: &'a [SpeciesPotential<'a>],
) -> Result<PreparedAtoms<'a>, ScfError> {
    if atoms.is_empty() {
        return Err(ScfError::InvalidInput(
            "mixed_basis: at least one atom required",
        ));
    }
    let mut positions = Vec::with_capacity(atoms.len());
    let mut ions = Vec::with_capacity(atoms.len());
    let mut electrons = 0.0_f64;
    for atom in atoms {
        if atom.fractional_position.iter().any(|x| !x.is_finite()) {
            return Err(ScfError::NonFinite);
        }
        let pot = potentials
            .iter()
            .find(|p| p.label == atom.species)
            .ok_or(ScfError::InvalidInput("mixed_basis: unknown species"))?
            .potential;
        let wrapped = atom.fractional_position.map(|x| x.rem_euclid(1.0));
        positions.push(cell.fractional_to_cartesian_bohr(wrapped));
        ions.push(Ion {
            charge: pot.z_valence(),
            fractional_position: atom.fractional_position,
        });
        electrons += pot.z_valence();
    }
    if !electrons.is_finite() || electrons <= 0.0 {
        return Err(ScfError::InvalidInput(
            "mixed_basis: total valence electrons must be positive and finite",
        ));
    }
    let mb_species: Vec<MixedBasisSpecies<'a>> = potentials
        .iter()
        .map(|p| MixedBasisSpecies {
            label: p.label,
            potential: p.potential,
        })
        .collect();
    Ok(PreparedAtoms {
        positions,
        mb_species,
        ions,
        electrons,
    })
}

struct GroupedSpeciesData<'a> {
    potentials: Vec<&'a dft_upf::Pseudopotential>,
    positions_by_species: Vec<Vec<[f64; 3]>>,
    grouped_to_atom: Vec<usize>,
}

impl<'a> GroupedSpeciesData<'a> {
    fn as_species(&self) -> Vec<Species<'_>> {
        self.potentials
            .iter()
            .zip(&self.positions_by_species)
            .map(|(&potential, pos)| Species {
                potential,
                positions_bohr: pos.as_slice(),
            })
            .collect()
    }
}

fn grouped_species_and_map<'a>(
    atoms: &'a [Atom],
    positions: &[[f64; 3]],
    potentials: &'a [SpeciesPotential<'a>],
) -> Result<GroupedSpeciesData<'a>, ScfError> {
    let mut labels: Vec<&'a str> = Vec::new();
    let mut pot_list: Vec<&'a dft_upf::Pseudopotential> = Vec::new();
    let mut pos_by_sp: Vec<Vec<[f64; 3]>> = Vec::new();
    let mut idx_by_sp: Vec<Vec<usize>> = Vec::new();
    for (atom_idx, (a, &pos)) in atoms.iter().zip(positions).enumerate() {
        if let Some(sp_i) = labels.iter().position(|&l| l == a.species.as_str()) {
            pos_by_sp[sp_i].push(pos);
            idx_by_sp[sp_i].push(atom_idx);
        } else {
            let sp = potentials
                .iter()
                .find(|p| p.label == a.species)
                .ok_or(ScfError::InvalidInput("mixed_basis: unknown species"))?;
            labels.push(sp.label);
            pot_list.push(sp.potential);
            pos_by_sp.push(vec![pos]);
            idx_by_sp.push(vec![atom_idx]);
        }
    }
    let mut grouped_to_atom = Vec::with_capacity(atoms.len());
    for list in idx_by_sp {
        grouped_to_atom.extend(list);
    }
    Ok(GroupedSpeciesData {
        potentials: pot_list,
        positions_by_species: pos_by_sp,
        grouped_to_atom,
    })
}

fn unpermute_forces(
    grouped: &[[f64; 3]],
    grouped_to_atom: &[usize],
    natoms: usize,
) -> Vec<[f64; 3]> {
    let mut out = vec![[0.0; 3]; natoms];
    for (&f, &atom_idx) in grouped.iter().zip(grouped_to_atom) {
        out[atom_idx] = f;
    }
    out
}

fn build_initial_density(
    options: &ScfOptions,
    density_basis: &PlaneWaveBasis,
    density_grid: &FftGridSpec,
    volume: f64,
    species: &[Species<'_>],
    electrons: f64,
    fft: &mut FftPlan3d,
) -> Result<(Array3<f64>, DensityStartKind), ScfError> {
    let dims = density_grid.dims();
    let n_grid = dims[0] * dims[1] * dims[2];
    let dv = volume / n_grid as f64;
    let uniform = || Array3::from_elem(dims, electrons / volume);

    if options.start_density != StartDensity::Atomic {
        return Ok((uniform(), DensityStartKind::Uniform));
    }
    let all_have_rhoatom = species.iter().all(|s| {
        let vals = &s.potential.raw().rhoatom.values;
        vals.len() == s.potential.mesh().r().len() && vals.iter().any(|&v| v != 0.0)
    });
    if !all_have_rhoatom {
        return Ok((uniform(), DensityStartKind::Uniform));
    }

    let mut coeffs = vec![Complex64::default(); density_basis.vectors().len()];
    for sp in species {
        let mesh = sp.potential.mesh();
        let rhoatom = &sp.potential.raw().rhoatom.values;
        let mut shell_cache: std::collections::HashMap<u64, f64> = std::collections::HashMap::new();
        for (out, g) in coeffs.iter_mut().zip(density_basis.vectors()) {
            let key = g.norm_squared.to_bits();
            let radial = match shell_cache.get(&key) {
                Some(&v) => v,
                None => {
                    let q = g.norm_squared.sqrt();
                    let integrand: Vec<f64> = mesh
                        .r()
                        .iter()
                        .zip(rhoatom)
                        .map(|(&r, &v)| {
                            let j0 = dft_upf::radial::spherical_bessel(0, q * r).unwrap_or(0.0);
                            v * j0
                        })
                        .collect();
                    let val = mesh
                        .integrate(&integrand)
                        .map_err(|e| ScfError::Numerical(e.to_string()))?;
                    shell_cache.insert(key, val);
                    val
                }
            };
            *out += (radial / volume) * structure_factor(g.cartesian, sp.positions_bohr)?;
        }
    }
    let mut real = Array3::zeros(dims);
    fft.to_real(&density_grid.scatter(&coeffs)?, &mut real)?;
    let mut n = real.mapv(|z| z.re.max(1e-12));
    let total = n.sum() * dv;
    if !total.is_finite() || total <= 0.0 {
        return Ok((uniform(), DensityStartKind::Uniform));
    }
    n.mapv_inplace(|v| v * (electrons / total));
    Ok((n, DensityStartKind::Atomic))
}

/// Exact Hartree Coulomb energy $E_H[\Delta n] = \frac{\Omega}{2} \sum_{\mathbf{G} \ne 0}
/// \frac{4\pi}{|\mathbf{G}|^2} |\Delta n(\mathbf{G})|^2$ of a signed density difference.
fn hartree_difference_energy(
    a: &Array3<f64>,
    b: &Array3<f64>,
    density_basis: &PlaneWaveBasis,
    density_grid: &FftGridSpec,
    volume: f64,
    fft: &mut FftPlan3d,
) -> Result<f64, ScfError> {
    let dims = density_grid.dims();
    let diff = Array3::from_shape_vec(
        dims,
        a.iter()
            .zip(b)
            .map(|(&va, &vb)| Complex64::new(va - vb, 0.0))
            .collect(),
    )
    .map_err(|e| ScfError::Numerical(e.to_string()))?;
    let mut diff_g = Array3::zeros(dims);
    fft.to_reciprocal(&diff, &mut diff_g)?;
    let gathered = density_grid.gather(&diff_g)?;
    let mut sum = 0.0_f64;
    for (g, &c) in density_basis.vectors().iter().zip(&gathered) {
        if g.miller == [0; 3] || g.norm_squared == 0.0 {
            continue;
        }
        sum += c.norm_sqr() / g.norm_squared;
    }
    Ok(0.5 * volume * 4.0 * PI * sum)
}

enum ActiveMbHam {
    Serial(Box<MixedBasisHamiltonian>),
    Distributed {
        ham: Box<DistributedMixedBasisHamiltonian>,
        nl_aug: NonlocalOperator,
        aug_range: std::ops::Range<usize>,
    },
}

impl ActiveMbHam {
    fn space(&self) -> &MixedBasisSpace {
        match self {
            Self::Serial(h) => h.space(),
            Self::Distributed { ham, .. } => ham.space(),
        }
    }

    fn lift_block(&self, u_mixed: &ComplexMatrix) -> Result<ComplexMatrix, MixedBasisError> {
        self.space().lift_block(u_mixed)
    }

    fn nl_aug(&self) -> &NonlocalOperator {
        match self {
            Self::Serial(h) => h.ham_aug().nonlocal(),
            Self::Distributed { nl_aug, .. } => nl_aug,
        }
    }

    fn set_hubbard_projectors(
        &mut self,
        proj_mixed: &ComplexMatrix,
        site_dims: &[usize],
    ) -> Result<(), ScfError> {
        match self {
            Self::Serial(h) => h
                .set_hubbard_projectors(proj_mixed.clone(), site_dims)
                .map_err(mb_err),
            Self::Distributed { ham, .. } => ham
                .set_hubbard_projectors(proj_mixed, site_dims)
                .map_err(mb_err),
        }
    }

    fn set_hubbard_coupling(
        &mut self,
        v: &HubbardOccupations,
        spin: usize,
    ) -> Result<(), ScfError> {
        match self {
            Self::Serial(h) => h.set_hubbard_coupling(v, spin).map_err(mb_err),
            Self::Distributed { ham, .. } => ham.set_hubbard_coupling(v, spin).map_err(mb_err),
        }
    }
}

/// Run-owned DFT+U (Dudarev) Hubbard state for the PW+AO mixed-basis driver (S3, ADR 0066).
///
/// Hubbard atomic-orbital projectors $\tilde{\Phi}_{\mathrm{aug}}(\mathbf{k})$ are constructed
/// on the augmentation plane-wave sphere `basis_aug` (matching pure PW at `ecut_aug`) and
/// projected once at setup into the orthonormal mixed basis via
/// $P_{\mathrm{mixed}}(\mathbf{k}) = Q_{\mathbf{k}}^\dagger \tilde{\Phi}_{\mathrm{aug}}(\mathbf{k})$.
struct MixedBasisHubbard {
    model: HubbardModel,
    sites: Vec<HubbardSite>,
    records: Vec<SiteRecord>,
    ao_labels: Vec<String>,
    ao_columns: usize,
    active: bool,
    proj_mixed_per_k: Vec<ComplexMatrix>,
    n_in: HubbardOccupations,
    v: HubbardOccupations,
    weights: Vec<f64>,
    min_overlap_eigenvalue: Vec<f64>,
    orthonormality_defect: f64,
    fingerprint_text: String,
}

impl MixedBasisHubbard {
    #[allow(clippy::too_many_arguments)]
    fn new<K: Collective>(
        model: &HubbardModel,
        cell: &Cell,
        atoms: &[Atom],
        potentials: &[SpeciesPotential<'_>],
        bases_aug: &[PlaneWaveBasis],
        mb_hams: &mut [ActiveMbHam],
        comm: &K,
        rule: crate::RadialEvenRule,
    ) -> Result<Self, ScfError> {
        let hub_err = |e: phys_hubbard::HubbardError| ScfError::Numerical(e.to_string());
        model.validate(potentials)?;
        let pp_of = |label: &str| {
            potentials
                .iter()
                .find(|p| p.label == label)
                .map(|p| p.potential)
                .ok_or(ScfError::InvalidInput(
                    "hubbard: atom species without potential",
                ))
        };

        let mut channels = Vec::new();
        let mut ao_labels = Vec::new();
        let mut hubbard_columns = Vec::new();
        let mut sites = Vec::new();
        let mut records = Vec::new();
        let mut column = 0usize;
        for (a, atom) in atoms.iter().enumerate() {
            let pp = pp_of(&atom.species)?;
            let wfcs = pp.atomic_wavefunctions().unwrap_or(&[]);
            for (c, w) in wfcs.iter().enumerate() {
                if w.l > phys_hubbard::MAX_L {
                    continue;
                }
                let label = w
                    .label
                    .clone()
                    .unwrap_or_else(|| format!("chi{}_l{}", c + 1, w.l));
                channels.push(AoChannel {
                    atom: a,
                    position_cartesian_bohr: cell
                        .fractional_to_cartesian_bohr(atom.fractional_position),
                    potential: pp,
                    channel: c,
                    l: w.l,
                });
                ao_labels.push(format!("{}#{}:{}", atom.species, a + 1, label));
                if let Some(shell) = model
                    .shells
                    .iter()
                    .find(|s| s.species == atom.species && s.channel == c)
                {
                    hubbard_columns.extend(column..column + 2 * w.l + 1);
                    sites.push(HubbardSite {
                        atom: a,
                        l: w.l,
                        u_eff_ha: shell.u_eff_ha(),
                    });
                    records.push(SiteRecord {
                        atom: a,
                        species: atom.species.clone(),
                        channel_label: label,
                        channel: c,
                        l: w.l,
                        u_ha: shell.u_ha,
                        j_ha: shell.j_ha,
                    });
                }
                column += 2 * w.l + 1;
            }
        }
        if sites.is_empty() {
            return Err(ScfError::InvalidInput(
                "hubbard: no atom carries a [[hubbard.site]] shell",
            ));
        }

        let dims: Vec<usize> = sites.iter().map(HubbardSite::dim).collect();
        let active = model.active();
        let volume = cell.volume_bohr3();
        let mut proj_mixed_per_k = Vec::with_capacity(bases_aug.len());
        let mut min_overlap_eigenvalue = Vec::with_capacity(bases_aug.len());
        let mut orthonormality_defect = 0.0_f64;

        for (ik, basis_aug) in bases_aug.iter().enumerate() {
            let ao = hubbard_projectors::atomic_orbital_columns(basis_aug, volume, &channels, rule)
                .map_err(hub_err)?;
            let cols =
                hubbard_projectors::hubbard_columns(&ao, &hubbard_columns, model.projector, ik)
                    .map_err(hub_err)?;
            if model.projector == ProjectorKind::OrthoAtomic && cols.orthonormality_defect > 1e-12 {
                return Err(ScfError::Numerical(format!(
                    "hubbard: ortho-atomic orthonormality defect {:e} > 1e-12 at k index {ik}",
                    cols.orthonormality_defect
                )));
            }
            orthonormality_defect = orthonormality_defect.max(cols.orthonormality_defect);
            min_overlap_eigenvalue.push(cols.min_overlap_eigenvalue);

            let proj_mixed = mb_hams[ik]
                .space()
                .project_block(&cols.columns)
                .map_err(mb_err)?;
            if active {
                mb_hams[ik].set_hubbard_projectors(&proj_mixed, &dims)?;
            }
            proj_mixed_per_k.push(proj_mixed);
        }

        // Unpolarized isotropic start (spins = 1; per-spin trace = occ / 2).
        let mut traces = Vec::with_capacity(sites.len());
        for (site, rec) in sites.iter().zip(&records) {
            let pp = pp_of(&rec.species)?;
            let oc = pp
                .atomic_wavefunctions()
                .and_then(|w| w[rec.channel].occupation)
                .unwrap_or(0.0)
                .max(0.0);
            let d = site.dim() as f64;
            traces.push((oc / 2.0).min(d));
        }
        let n_in = HubbardOccupations::isotropic(1, &dims, &traces).map_err(hub_err)?;
        let factor = dft_numerics::switches::number(dft_numerics::switches::Id::HUBBARD_MIX_WEIGHT)
            .unwrap_or(1.0);
        let abs_sites: Vec<HubbardSite> = sites
            .iter()
            .map(|s| HubbardSite {
                u_eff_ha: s.u_eff_ha.abs(),
                ..s.clone()
            })
            .collect();
        let mut weights = n_in
            .parameter_weights(&abs_sites, 2.0 * factor)
            .map_err(hub_err)?;
        if comm.rank() != 0 {
            weights.fill(0.0);
        }
        let fingerprint_text = ref_hubbard::fingerprint(model, &ao_labels, &records, potentials);
        let v = n_in.clone();
        Ok(Self {
            model: model.clone(),
            sites,
            records,
            ao_labels,
            ao_columns: column,
            active,
            proj_mixed_per_k,
            n_in,
            v,
            weights,
            min_overlap_eigenvalue,
            orthonormality_defect,
            fingerprint_text,
        })
    }

    fn mixed_parameters(&self) -> usize {
        if self.active && self.model.mixing == HubbardMixing::Joint {
            self.n_in.parameter_count()
        } else {
            0
        }
    }

    fn prepare(&mut self, mb_hams: &mut [ActiveMbHam]) -> Result<(), ScfError> {
        if !self.active {
            return Ok(());
        }
        phys_hubbard::potential(&self.n_in, &self.sites, &mut self.v)
            .map_err(|e| ScfError::Numerical(e.to_string()))?;
        for mb in mb_hams {
            mb.set_hubbard_coupling(&self.v, 0)?;
        }
        Ok(())
    }

    fn accumulate_output(
        &self,
        packs: &[KSolvePack],
        points: &[KPoint],
        occupations_per_k: &[Vec<f64>],
    ) -> Result<HubbardOutput, ScfError> {
        let hub_err = |e: phys_hubbard::HubbardError| ScfError::Numerical(e.to_string());
        let mut n_out = HubbardOccupations::for_sites(1, &self.sites).map_err(hub_err)?;
        for (ik, (pack, point)) in packs.iter().zip(points).enumerate() {
            let proj = &self.proj_mixed_per_k[ik];
            let n_hub = proj.cols();
            let mut p_col = vec![Complex64::default(); n_hub];
            for (b, &occ_b) in occupations_per_k[ik].iter().enumerate() {
                if occ_b == 0.0 {
                    continue;
                }
                let u_col = pack.u_mixed.column(b);
                // Exact fixed-order inner product p_j = <P_mixed[:, j] | u_b>.
                for (j, slot) in p_col.iter_mut().enumerate() {
                    let mut sum = Complex64::default();
                    for (a, u) in proj.column(j).iter().zip(u_col) {
                        sum += a.conj() * u;
                    }
                    *slot = sum;
                }
                // Unpolarized Occupations stores per-spin n^s (multiplicity = 2).
                n_out.add_band(0, &p_col, point.weight * occ_b * 0.5);
            }
        }
        let hermiticity_defect = n_out.hermitize();
        let max_imag_before_tr = n_out.max_imag();
        let out_e = phys_hubbard::energy(&n_out, &self.sites).map_err(hub_err)?;
        let in_e = phys_hubbard::energy(&self.n_in, &self.sites).map_err(hub_err)?;
        let ledger = crate::energy::HubbardEnergyLedger {
            energy_ha: out_e.total_ha,
            per_block_ha: out_e.per_block_ha,
            band_term_ha: phys_hubbard::trace_product(&self.v, &n_out).map_err(hub_err)?,
            input_energy_ha: in_e.total_ha,
            input_band_term_ha: phys_hubbard::trace_product(&self.v, &self.n_in)
                .map_err(hub_err)?,
            remainder_ha: phys_hubbard::remainder(&self.n_in, &n_out, &self.sites)
                .map_err(hub_err)?,
            max_abs_delta_n: n_out.max_abs_difference(&self.n_in).map_err(hub_err)?,
        };
        Ok(HubbardOutput {
            n_in: self.n_in.clone(),
            n_out,
            ledger,
            diagnostics: OutputDiagnostics {
                hermiticity_defect,
                max_imag_before_tr,
                symmetrization_defect: 0.0,
            },
        })
    }

    fn residual_norm(
        &self,
        n_out: &HubbardOccupations,
        n_in: &HubbardOccupations,
    ) -> Result<f64, ScfError> {
        let d2 = n_out
            .frobenius_distance2(n_in)
            .map_err(|e| ScfError::Numerical(e.to_string()))?;
        let factor = dft_numerics::switches::number(dft_numerics::switches::Id::HUBBARD_MIX_WEIGHT)
            .unwrap_or(1.0);
        let mut total = 0.0_f64;
        for (i, site) in self.sites.iter().enumerate() {
            total += 2.0 * factor * n_in.multiplicity() * site.u_eff_ha.abs() * d2[i];
        }
        Ok(total)
    }

    fn advance(
        &mut self,
        mixed: Option<&[Complex64]>,
        n_out: &HubbardOccupations,
        fraction: f64,
    ) -> Result<(), ScfError> {
        let mut next = self.n_in.clone();
        match mixed {
            Some(tail) if self.mixed_parameters() > 0 => next
                .unpack(tail)
                .map_err(|e| ScfError::Numerical(e.to_string()))?,
            _ => next.clone_from(n_out),
        }
        if fraction < 1.0 {
            for (a, b) in next.as_mut_slice().iter_mut().zip(self.n_in.as_slice()) {
                *a = b + fraction * (*a - b);
            }
        }
        self.n_in = next;
        Ok(())
    }

    fn verification_checks(
        &self,
        before: &HubbardOccupations,
        after: &HubbardOccupations,
        eps_class_ha: f64,
    ) -> Result<VerificationChecks, ScfError> {
        hubbard_verification_checks(&self.sites, before, after, eps_class_ha)
    }

    fn deliver(
        &self,
        out: &HubbardOutput,
        verification: Option<VerificationChecks>,
        history: Vec<f64>,
    ) -> Result<HubbardDelivery, ScfError> {
        Ok(HubbardDelivery {
            model: self.model.clone(),
            sites: self.records.clone(),
            u_eff_ha: self.sites.iter().map(|s| s.u_eff_ha).collect(),
            active: self.active,
            ao_labels: self.ao_labels.clone(),
            ao_columns: self.ao_columns,
            fingerprint_text: self.fingerprint_text.clone(),
            n_in: out.n_in.clone(),
            n_out: out.n_out.clone(),
            ledger: out.ledger.clone(),
            diagnostics: out.diagnostics.clone(),
            min_overlap_eigenvalue: self.min_overlap_eigenvalue.clone(),
            orthonormality_defect: self.orthonormality_defect,
            occupation_residual: RefHubbard::max_frobenius(&out.n_out, &out.n_in)?,
            verification,
            history,
        })
    }
}

struct DistFieldEval {
    hartree_energy: f64,
    xc_energy: f64,
    xc_potential_integral: f64,
    vh_planes: Vec<f64>,
    vxc_planes: Vec<f64>,
    nlcc: Option<crate::energy::CoreXcLedger>,
}

struct DistFieldState {
    fields: StartFields,
    plane_offsets: Vec<usize>,
    ionic_planes: Vec<f64>,
    ionic_g0: f64,
    core_planes: Option<Vec<f64>>,
    pbe_core: Option<PbeCore>,
    g2_rec: Vec<f64>,
    density_cutoff_g2: f64,
}

type InitialDensity = (Array3<f64>, DensityStartKind);

impl DistFieldState {
    /// Build distributed `StartFields` plus MPI-parallel ionic local potential, optional
    /// NLCC core density (and `PbeCore`), and optional initial atomic density directly on
    /// owned real-space planes (`1/P` radial Bessel work per rank, zero full-box setup arrays).
    #[allow(clippy::too_many_arguments)]
    fn new_distributed_initial<K: Collective>(
        comm: &K,
        cell: &Cell,
        dims: [usize; 3],
        ecut_aug_ha: f64,
        options: &ScfOptions,
        density_basis_aug: &PlaneWaveBasis,
        density_grid_aug: &FftGridSpec,
        grouped_species: &[Species<'_>],
        electrons: f64,
        need_initial_density: bool,
    ) -> Result<(Self, Option<InitialDensity>), ScfError> {
        let mut fields = StartFields::new(dims, comm)?;
        let plane_offsets = fields.plane_offsets();
        let volume = cell.volume_bohr3();
        let n_grid = dims[0] * dims[1] * dims[2];
        let dv = volume / n_grid as f64;
        let vectors = density_basis_aug.vectors();
        let n_g = vectors.len();
        let ranks = comm.size();
        let rank = comm.rank();

        let counts = dft_mpi::block_counts(n_g, ranks);
        let disps = dft_mpi::block_displacements(&counts);
        let r0 = disps[rank];
        let r1 = r0 + counts[rank];
        let g_to_fft = density_grid_aug.g_to_fft();
        let recv_counts_c: Vec<usize> = counts.iter().map(|&c| 2 * c).collect();

        // Map full-box reciprocal flat indices owned by this rank -> local index in fields.
        let rec_len = fields.reciprocal_indices().len();
        let mut rec_lookup: std::collections::HashMap<usize, usize> =
            std::collections::HashMap::with_capacity(rec_len);
        for (loc, &flat) in fields.reciprocal_indices().iter().enumerate() {
            rec_lookup.insert(flat, loc);
        }
        let scatter_to_owned = |all_f: &[f64]| -> Vec<Complex64> {
            let mut owned = vec![Complex64::default(); rec_len];
            for (ig, &ijk) in g_to_fft.iter().enumerate() {
                let flat = (ijk[0] * dims[1] + ijk[1]) * dims[2] + ijk[2];
                if let Some(&loc) = rec_lookup.get(&flat) {
                    owned[loc] = Complex64::new(all_f[2 * ig], all_f[2 * ig + 1]);
                }
            }
            owned
        };

        // 1) Distributed ionic local potential via bit-identical `ionic_local_rows`.
        let ionic_part = agree_local_result(
            comm,
            ionic_local_rows(density_basis_aug, volume, grouped_species, r0..r1)
                .map_err(ScfError::from),
            "mixed_basis ionic_local_rows",
        )?;
        let send_ion: Vec<f64> = ionic_part.iter().flat_map(|z| [z.re, z.im]).collect();
        let mut all_ion = vec![0.0_f64; 2 * n_g];
        comm.allgatherv_f64(&send_ion, &recv_counts_c, &mut all_ion)
            .map_err(|e| ScfError::Numerical(format!("mixed_basis ionic gather: {e}")))?;
        let mut ionic_g0 = 0.0_f64;
        for (ig, g) in vectors.iter().enumerate() {
            if g.miller == [0; 3] {
                ionic_g0 = all_ion[2 * ig];
                break;
            }
        }
        let ionic_owned = scatter_to_owned(&all_ion);
        drop(all_ion);
        let ionic_planes = fields.inverse(comm, &ionic_owned)?;

        // 2) Distributed NLCC core density (when any species has core_density).
        let has_core = grouped_species
            .iter()
            .any(|s| s.potential.core_density().is_some());
        let core_planes = if has_core {
            let core_part = agree_local_result(
                comm,
                (|| -> Result<Vec<Complex64>, ScfError> {
                    let mut part = vec![Complex64::default(); r1 - r0];
                    for s in grouped_species {
                        if let Some(core) = s.potential.core_density() {
                            let mut shells: std::collections::HashMap<u64, f64> =
                                std::collections::HashMap::new();
                            for (out, g) in part.iter_mut().zip(&vectors[r0..r1]) {
                                let key = g.norm_squared.to_bits();
                                let radial = match shells.get(&key) {
                                    Some(&v) => v,
                                    None => {
                                        let v = dft_upf::radial::spherical_density_transform(
                                            s.potential.mesh(),
                                            core,
                                            g.norm_squared.sqrt(),
                                        )
                                        .map_err(|e| ScfError::Numerical(e.to_string()))?;
                                        shells.insert(key, v);
                                        v
                                    }
                                };
                                *out += (radial / volume)
                                    * structure_factor(g.cartesian, s.positions_bohr)?;
                            }
                        }
                    }
                    Ok(part)
                })(),
                "mixed_basis core_density",
            )?;
            let send_core: Vec<f64> = core_part.iter().flat_map(|z| [z.re, z.im]).collect();
            let mut all_core = vec![0.0_f64; 2 * n_g];
            comm.allgatherv_f64(&send_core, &recv_counts_c, &mut all_core)
                .map_err(|e| ScfError::Numerical(format!("mixed_basis core gather: {e}")))?;
            let core_owned = scatter_to_owned(&all_core);
            drop(all_core);
            Some(fields.inverse(comm, &core_owned)?)
        } else {
            None
        };

        let pbe_core = if options.functional == Functional::Pbe {
            core_planes
                .as_ref()
                .map(|c| PbeCore::from_core(&mut fields, comm, c))
                .transpose()?
        } else {
            None
        };

        // 3) Optional distributed initial atomic density.
        let init_density = if need_initial_density {
            let all_have_rhoatom = options.start_density == StartDensity::Atomic
                && grouped_species.iter().all(|s| {
                    let vals = &s.potential.raw().rhoatom.values;
                    vals.len() == s.potential.mesh().r().len() && vals.iter().any(|&v| v != 0.0)
                });
            if !all_have_rhoatom {
                Some((
                    Array3::from_elem(dims, electrons / volume),
                    DensityStartKind::Uniform,
                ))
            } else {
                let rho_part = agree_local_result(
                    comm,
                    (|| -> Result<Vec<Complex64>, ScfError> {
                        let mut part = vec![Complex64::default(); r1 - r0];
                        for sp in grouped_species {
                            let mesh = sp.potential.mesh();
                            let rhoatom = &sp.potential.raw().rhoatom.values;
                            let mut shell_cache: std::collections::HashMap<u64, f64> =
                                std::collections::HashMap::new();
                            for (out, g) in part.iter_mut().zip(&vectors[r0..r1]) {
                                let key = g.norm_squared.to_bits();
                                let radial = match shell_cache.get(&key) {
                                    Some(&v) => v,
                                    None => {
                                        let q = g.norm_squared.sqrt();
                                        let integrand: Vec<f64> = mesh
                                            .r()
                                            .iter()
                                            .zip(rhoatom)
                                            .map(|(&r, &v)| {
                                                let j0 =
                                                    dft_upf::radial::spherical_bessel(0, q * r)
                                                        .unwrap_or(0.0);
                                                v * j0
                                            })
                                            .collect();
                                        let val = mesh
                                            .integrate(&integrand)
                                            .map_err(|e| ScfError::Numerical(e.to_string()))?;
                                        shell_cache.insert(key, val);
                                        val
                                    }
                                };
                                *out += (radial / volume)
                                    * structure_factor(g.cartesian, sp.positions_bohr)?;
                            }
                        }
                        Ok(part)
                    })(),
                    "mixed_basis rhoatom",
                )?;
                let send_rho: Vec<f64> = rho_part.iter().flat_map(|z| [z.re, z.im]).collect();
                let mut all_rho = vec![0.0_f64; 2 * n_g];
                comm.allgatherv_f64(&send_rho, &recv_counts_c, &mut all_rho)
                    .map_err(|e| ScfError::Numerical(format!("mixed_basis rhoatom gather: {e}")))?;
                let rho_owned = scatter_to_owned(&all_rho);
                drop(all_rho);
                let mut n_planes = fields.inverse(comm, &rho_owned)?;
                for v in &mut n_planes {
                    *v = v.max(1e-12);
                }
                let local_sum: f64 = n_planes.iter().sum::<f64>() * dv;
                let mut global_sum = [0.0_f64];
                comm.tree_sum_f64(&[local_sum], &mut global_sum)
                    .map_err(|e| ScfError::Numerical(format!("mixed_basis rhoatom sum: {e}")))?;
                let total = global_sum[0];
                if !total.is_finite() || total <= 0.0 {
                    Some((
                        Array3::from_elem(dims, electrons / volume),
                        DensityStartKind::Uniform,
                    ))
                } else {
                    let scale = electrons / total;
                    for v in &mut n_planes {
                        *v *= scale;
                    }
                    let n_full = fields.gather(comm, &n_planes)?;
                    Some((n_full, DensityStartKind::Atomic))
                }
            }
        } else {
            None
        };

        let b = cell.reciprocal_columns_inverse_bohr();
        let g2_rec: Vec<f64> = fields
            .reciprocal_indices()
            .iter()
            .map(|&g| {
                let ijk = [g / (dims[1] * dims[2]), g / dims[2] % dims[1], g % dims[2]];
                let m = std::array::from_fn(|a| {
                    if ijk[a] <= (dims[a] - 1) / 2 {
                        ijk[a] as i32
                    } else {
                        ijk[a] as i32 - dims[a] as i32
                    }
                });
                g_squared(b, m)
            })
            .collect();
        let density_cutoff_g2 = 2.0 * 4.0 * ecut_aug_ha * (1.0 + dft_basis::CUTOFF_TOLERANCE);
        Ok((
            Self {
                fields,
                plane_offsets,
                ionic_planes,
                ionic_g0,
                core_planes,
                pbe_core,
                g2_rec,
                density_cutoff_g2,
            },
            init_density,
        ))
    }

    fn slice_planes(&self, full: &Array3<f64>) -> Result<Vec<f64>, ScfError> {
        let s = full
            .as_slice()
            .ok_or(ScfError::InvalidInput("mixed_basis: noncontiguous density"))?;
        Ok(self.plane_offsets.iter().map(|&i| s[i]).collect())
    }

    fn evaluate_fields<K: Collective>(
        &mut self,
        comm: &K,
        cell: &Cell,
        options: &ScfOptions,
        density: &[f64],
        electrons: f64,
    ) -> Result<DistFieldEval, ScfError> {
        let dims = self.fields.dims();
        let dv = cell.volume_bohr3() / dims.iter().product::<usize>() as f64;
        let screening = dft_physics::xc::screen_negative();
        let total = screening.then(|| {
            density
                .iter()
                .enumerate()
                .map(|(i, n)| n + self.core_planes.as_ref().map_or(0.0, |c| c[i]))
                .collect::<Vec<_>>()
        });
        if let Some(total) = &total {
            dft_physics::gga::distributed::audit(
                &self.fields,
                comm,
                total,
                dv,
                "total",
                Some(electrons),
            )?;
        }
        let _scope = screening.then(|| {
            dft_physics::xc::screening_scope(
                dft_physics::xc::screening_stage(),
                true,
                Some(electrons),
            )
        });
        let mut coeff = self.fields.forward(comm, density)?;
        let pbe = if options.functional == Functional::Pbe {
            Some(if let Some(core) = &mut self.pbe_core {
                core.evaluate(
                    options.pw92_prefactor,
                    &mut self.fields,
                    comm,
                    cell,
                    density,
                    &coeff,
                    self.core_planes.as_ref().expect("core planes"),
                )?
            } else {
                dft_physics::gga::distributed::evaluate_pw92(
                    options.pw92_prefactor,
                    &mut self.fields,
                    comm,
                    cell,
                    density,
                    &coeff,
                )?
            })
        } else {
            None
        };
        for (v, (&g, &g2)) in coeff
            .iter_mut()
            .zip(self.fields.reciprocal_indices().iter().zip(&self.g2_rec))
        {
            *v = if g == 0 || g2 == 0.0 {
                Complex64::default()
            } else {
                *v * (4.0 * PI / g2)
            };
        }
        let vh_planes = self.fields.inverse(comm, &coeff)?;
        let eh_local = 0.5
            * dv
            * density
                .iter()
                .zip(&vh_planes)
                .map(|(n, v)| n * v)
                .sum::<f64>();
        let xc_res = if let Some(x) = pbe {
            Ok((x.potential, x.energy))
        } else if density.is_empty() {
            Ok((Vec::new(), 0.0))
        } else {
            let n = Array3::from_shape_vec(
                [density.len(), 1, 1],
                if let Some(total) = &total {
                    total.clone()
                } else if let Some(core) = &self.core_planes {
                    density
                        .iter()
                        .zip(core)
                        .map(|(n, c)| (n + c).abs())
                        .collect()
                } else {
                    density.iter().map(|n| n.abs()).collect()
                },
            )
            .map_err(|e| ScfError::Numerical(e.to_string()))?;
            let x = match options.functional {
                Functional::LdaPz => dft_physics::xc::evaluate(&n, dv * n.len() as f64),
                Functional::LdaPw => dft_physics::spin::unpolarized_pw(&n, dv * n.len() as f64),
                Functional::Pbe => unreachable!("PBE handled above"),
            };
            x.map(|x| (x.potential.into_raw_vec_and_offset().0, x.energy.0))
        };
        dft_physics::xc::agree_error(comm, xc_res.as_ref().err().map(ToString::to_string))?;
        let (vxc_planes, ex_local) = xc_res.map_err(|e| ScfError::Numerical(e.to_string()))?;
        let vx_local = dv
            * density
                .iter()
                .zip(&vxc_planes)
                .map(|(n, v)| n * v)
                .sum::<f64>();
        let core_local = self.core_planes.as_ref().map(|core| {
            [
                dv * core.iter().sum::<f64>(),
                dv * core
                    .iter()
                    .zip(&vxc_planes)
                    .map(|(c, v)| c * v)
                    .sum::<f64>(),
            ]
        });
        let (hartree_energy, xc_energy, xc_potential_integral, nlcc) = if let Some(c) = core_local {
            let mut global = [0.0_f64; 5];
            comm.tree_sum_f64(&[eh_local, ex_local, vx_local, c[0], c[1]], &mut global)
                .map_err(|e| ScfError::Numerical(format!("mixed_basis field sum: {e}")))?;
            (
                global[0],
                global[1],
                global[2],
                Some(crate::energy::CoreXcLedger {
                    core_electrons: global[3],
                    core_potential_integral_ha: global[4],
                    valence_potential_integral_ha: global[2],
                }),
            )
        } else {
            let mut global = [0.0_f64; 3];
            comm.tree_sum_f64(&[eh_local, ex_local, vx_local], &mut global)
                .map_err(|e| ScfError::Numerical(format!("mixed_basis field sum: {e}")))?;
            (global[0], global[1], global[2], None)
        };
        Ok(DistFieldEval {
            hartree_energy,
            xc_energy,
            xc_potential_integral,
            vh_planes,
            vxc_planes,
            nlcc,
        })
    }

    fn hartree_difference_energy<K: Collective>(
        &mut self,
        comm: &K,
        a: &Array3<f64>,
        b: &Array3<f64>,
        volume: f64,
    ) -> Result<f64, ScfError> {
        let sa = a
            .as_slice()
            .ok_or(ScfError::InvalidInput("mixed_basis: noncontiguous density"))?;
        let sb = b
            .as_slice()
            .ok_or(ScfError::InvalidInput("mixed_basis: noncontiguous density"))?;
        let diff_planes: Vec<f64> = self.plane_offsets.iter().map(|&i| sa[i] - sb[i]).collect();
        let diff_g = self.fields.forward(comm, &diff_planes)?;
        let mut local_sum = 0.0_f64;
        for (&c, (&g, &g2)) in diff_g
            .iter()
            .zip(self.fields.reciprocal_indices().iter().zip(&self.g2_rec))
        {
            if g != 0 && g2 > 0.0 && g2 <= self.density_cutoff_g2 {
                local_sum += c.norm_sqr() / g2;
            }
        }
        let mut global_sum = [0.0_f64];
        comm.tree_sum_f64(&[local_sum], &mut global_sum)
            .map_err(|e| ScfError::Numerical(format!("mixed_basis hartree diff sum: {e}")))?;
        Ok(0.5 * volume * 4.0 * PI * global_sum[0])
    }
}

/// Band-parallel MPI lift `psi_aug = Q * u_mixed` returning the global `n_aug × nbands` matrix.
/// Any rank-local failure (e.g. shape mismatch or non-finite lift on one rank's band slice) is
/// agreed collectively before `allgatherv_f64` so all ranks exit cleanly without deadlocking.
pub(crate) fn lift_block_mpi<K: Collective>(
    comm: &K,
    space: &MixedBasisSpace,
    u_mixed: &ComplexMatrix,
) -> Result<ComplexMatrix, ScfError> {
    let nbands = u_mixed.cols();
    if comm.size() <= 1 || nbands == 0 {
        return space.lift_block(u_mixed).map_err(mb_err);
    }
    let n_aug = space.n_aug();
    let n_m = space.n_mixed();
    let counts = dft_mpi::block_counts(nbands, comm.size());
    let disps = dft_mpi::block_displacements(&counts);
    let my_start = disps[comm.rank()];
    let my_count = counts[comm.rank()];

    let local_res = (|| -> Result<Vec<f64>, ScfError> {
        if u_mixed.rows() != n_m {
            return Err(ScfError::Numerical(format!(
                "lift_block_mpi expected {n_m} rows, got {}",
                u_mixed.rows()
            )));
        }
        if my_count == 0 {
            return Ok(Vec::new());
        }
        let mut u_mine =
            ComplexMatrix::zeros(n_m, my_count).map_err(|e| ScfError::Numerical(e.to_string()))?;
        for loc in 0..my_count {
            let col = u_mixed.column(my_start + loc);
            if col.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
                return Err(ScfError::NonFinite);
            }
            u_mine.column_mut(loc).copy_from_slice(col);
        }
        let psi_mine = space.lift_block(&u_mine).map_err(mb_err)?;
        Ok(psi_mine
            .as_slice()
            .iter()
            .flat_map(|z| [z.re, z.im])
            .collect::<Vec<f64>>())
    })();
    let local_f = agree_local_result(comm, local_res, "mixed_basis lift_block_mpi")?;
    let recv_counts: Vec<usize> = counts.iter().map(|&c| 2 * n_aug * c).collect();
    let mut all_f = vec![0.0_f64; 2 * n_aug * nbands];
    comm.allgatherv_f64(&local_f, &recv_counts, &mut all_f)
        .map_err(|e| ScfError::Numerical(format!("mixed_basis lift gather: {e}")))?;
    let data: Vec<Complex64> = all_f
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| Complex64::new(p[0], p[1]))
        .collect();
    ComplexMatrix::new(n_aug, nbands, data).map_err(|e| ScfError::Numerical(e.to_string()))
}

struct KSolvePack {
    evals: Vec<f64>,
    residuals: Vec<f64>,
    u_mixed: ComplexMatrix,
    u_local: Option<ComplexMatrix>,
    iters: usize,
    h_columns: usize,
    restarts: usize,
}

fn build_solve_record(
    eig_tol: f64,
    first_step: bool,
    nbands: usize,
    pack: &KSolvePack,
) -> SolveRecord {
    SolveRecord {
        ethr_ry: 2.0 * eig_tol,
        first_step,
        iterations: pack.iters,
        active_bands: Vec::new(),
        h_columns: pack.h_columns,
        reduced_orders: Vec::new(),
        restarts: pack.restarts,
        unconverged: pack.residuals.iter().filter(|&&r| r > eig_tol).count(),
        ritz_changes_ha: Vec::new(),
        inner_clocks: None,
        ritz_values_ha: Vec::new(),
        band_thresholds_ha: vec![eig_tol; nbands],
        corrections: Vec::new(),
        repairs: 0,
        dropped_corrections: 0,
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_single_k(
    mb: &MixedBasisHamiltonian,
    start_basis: &ComplexMatrix,
    warm: Option<&ComplexMatrix>,
    nbands: usize,
    occupied: usize,
    first_step: bool,
    ethr_ha: f64,
    max_iter: usize,
    strict_residual_tol: Option<f64>,
) -> Result<KSolvePack, ScfError> {
    let n_m = mb.space().n_mixed();
    if mb.uses_dense_solver() {
        let solved = mb
            .solve_eigenpairs(nbands, ethr_ha.min(1e-12), max_iter, warm)
            .map_err(mb_err)?;
        return Ok(KSolvePack {
            evals: solved.eigenvalues,
            residuals: solved.residuals,
            u_mixed: solved.eigenvectors,
            u_local: None,
            iters: solved.iterations,
            h_columns: solved.h_columns,
            restarts: solved.restarts,
        });
    }

    let mut total_iters = 0usize;
    let mut total_h_cols = 0usize;
    let mut total_restarts = 0usize;

    let (mut cur_u, mut cur_hx): (ComplexMatrix, Option<ComplexMatrix>) = if let Some(prev) = warm
        && prev.rows() == n_m
        && prev.cols() == nbands
    {
        (prev.clone(), None)
    } else {
        let (u0, hu0, rr_cols) = mb
            .rayleigh_ritz_start(start_basis, nbands)
            .map_err(mb_err)?;
        total_h_cols += rr_cols;
        (u0, Some(hu0))
    };

    let req_bands = if first_step {
        nbands
    } else {
        occupied.clamp(1, nbands)
    };
    let dav_iter_budget = max_iter.clamp(20, 40);
    let mut opts = RefDavidsonOptions::new(nbands, ethr_ha.max(5e-14), occupied.min(nbands));
    opts.first_step = first_step;
    opts.capacity = (4 * nbands).min(n_m);
    opts.max_iterations = dav_iter_budget;
    opts.placement = ReducedPlacement::Replicated;
    opts.return_hx = true;

    let mut last_evals = Vec::new();
    let mut last_residuals = Vec::new();
    const MAX_RETRIES: usize = 5;
    for attempt in 0..=MAX_RETRIES {
        let sol = mb
            .solve_reference_davidson(&cur_u, cur_hx.as_ref(), opts)
            .map_err(mb_err)?;
        total_iters += sol.iterations;
        total_h_cols += sol.h_columns;
        total_restarts += sol.restarts;
        cur_u = sol.eigenvectors;
        cur_hx = Some(sol.hx);
        last_evals = sol.eigenvalues;
        last_residuals = sol.residuals;

        let req_converged = sol.converged.iter().take(req_bands).all(|&c| c);
        if req_converged || attempt == MAX_RETRIES {
            break;
        }
    }

    // Strict residual certification polish when explicitly requested (strict SCF or verification).
    if let Some(res_tol) = strict_residual_tol {
        let max_req_res = last_residuals
            .iter()
            .take(req_bands)
            .copied()
            .fold(0.0_f64, f64::max);
        if max_req_res > res_tol {
            // Try one tight ref_davidson pass reusing cur_hx first (zero wasted H-applies).
            let mut polish_opts = RefDavidsonOptions::new(
                nbands,
                (res_tol * res_tol * 0.1).clamp(1e-15, 5e-14),
                req_bands,
            );
            polish_opts.first_step = req_bands == nbands;
            polish_opts.capacity = (4 * nbands).min(n_m);
            polish_opts.max_iterations = dav_iter_budget;
            polish_opts.placement = ReducedPlacement::Replicated;
            polish_opts.return_hx = true;
            if let Ok(sol) = mb.solve_reference_davidson(&cur_u, cur_hx.as_ref(), polish_opts) {
                total_iters += sol.iterations;
                total_h_cols += sol.h_columns;
                total_restarts += sol.restarts;
                cur_u = sol.eigenvectors;
                last_evals = sol.eigenvalues;
                last_residuals = sol.residuals;
            }
            let after_res = last_residuals
                .iter()
                .take(req_bands)
                .copied()
                .fold(0.0_f64, f64::max);
            if after_res > res_tol {
                // Exact residual-norm Davidson fallback when Ritz change already hit machine precision.
                let solved = mb
                    .solve_eigenpairs(nbands, res_tol, max_iter.max(80), Some(&cur_u))
                    .map_err(mb_err)?;
                total_iters += solved.iterations;
                total_h_cols += solved.h_columns;
                total_restarts += solved.restarts;
                cur_u = solved.eigenvectors;
                last_evals = solved.eigenvalues;
                last_residuals = solved.residuals;
            }
        }
    }

    Ok(KSolvePack {
        evals: last_evals,
        residuals: last_residuals,
        u_mixed: cur_u,
        u_local: None,
        iters: total_iters,
        h_columns: total_h_cols,
        restarts: total_restarts,
    })
}

#[allow(clippy::too_many_arguments)]
fn solve_single_k_distributed<K: Collective>(
    comm: &K,
    ham: &mut DistributedMixedBasisHamiltonian,
    start_basis: &ComplexMatrix,
    warm_local: Option<&ComplexMatrix>,
    nbands: usize,
    occupied: usize,
    first_step: bool,
    ethr_ha: f64,
    max_iter: usize,
    strict_residual_tol: Option<f64>,
) -> Result<KSolvePack, ScfError> {
    let n_m = ham.space().n_mixed();
    let local_len = ham.local_rows().len();
    if ham.uses_dense_solver() {
        let dummy = ComplexMatrix::zeros(local_len, nbands)
            .map_err(|e| ScfError::Numerical(e.to_string()))?;
        let mut opts = RefDavidsonOptions::new(nbands, ethr_ha.min(1e-12), occupied.min(nbands));
        opts.first_step = first_step;
        let solved = ham
            .solve_reference_davidson(comm, &dummy, None, opts)
            .map_err(mb_err)?;
        let u_mixed = ham
            .gather_global_rows(comm, &solved.eigenvectors_local)
            .map_err(mb_err)?;
        return Ok(KSolvePack {
            evals: solved.eigenvalues,
            residuals: solved.residuals,
            u_mixed,
            u_local: Some(solved.eigenvectors_local),
            iters: solved.iterations,
            h_columns: solved.h_columns,
            restarts: solved.restarts,
        });
    }

    let mut total_iters = 0usize;
    let mut total_h_cols = 0usize;
    let mut total_restarts = 0usize;

    let (mut cur_u, mut cur_hx): (ComplexMatrix, Option<ComplexMatrix>) = if let Some(prev) =
        warm_local
        && prev.rows() == local_len
        && prev.cols() == nbands
    {
        (prev.clone(), None)
    } else {
        let (u0, hu0, rr_cols) = ham
            .rayleigh_ritz_start(comm, start_basis, nbands)
            .map_err(mb_err)?;
        total_h_cols += rr_cols;
        (u0, Some(hu0))
    };

    let req_bands = if first_step {
        nbands
    } else {
        occupied.clamp(1, nbands)
    };
    let dav_iter_budget = max_iter.clamp(20, 40);
    let mut opts = RefDavidsonOptions::new(nbands, ethr_ha.max(5e-14), occupied.min(nbands));
    opts.first_step = first_step;
    opts.capacity = (4 * nbands).min(n_m);
    opts.max_iterations = dav_iter_budget;
    opts.placement = ReducedPlacement::Replicated;
    opts.return_hx = true;

    let mut last_evals = Vec::new();
    let mut last_residuals = Vec::new();
    const MAX_RETRIES: usize = 5;
    for attempt in 0..=MAX_RETRIES {
        let sol = ham
            .solve_reference_davidson(comm, &cur_u, cur_hx.as_ref(), opts)
            .map_err(mb_err)?;
        total_iters += sol.iterations;
        total_h_cols += sol.h_columns;
        total_restarts += sol.restarts;
        cur_u = sol.eigenvectors_local;
        cur_hx = Some(sol.hx_local);
        last_evals = sol.eigenvalues;
        last_residuals = sol.residuals;

        let req_converged = sol.converged.iter().take(req_bands).all(|&c| c);
        if req_converged || attempt == MAX_RETRIES {
            break;
        }
    }

    if let Some(res_tol) = strict_residual_tol {
        let max_req_res = last_residuals
            .iter()
            .take(req_bands)
            .copied()
            .fold(0.0_f64, f64::max);
        if max_req_res > res_tol {
            let mut polish_opts = RefDavidsonOptions::new(
                nbands,
                (res_tol * res_tol * 0.1).clamp(1e-15, 5e-14),
                req_bands,
            );
            polish_opts.first_step = req_bands == nbands;
            polish_opts.capacity = (4 * nbands).min(n_m);
            polish_opts.max_iterations = dav_iter_budget;
            polish_opts.placement = ReducedPlacement::Replicated;
            polish_opts.return_hx = true;
            if let Ok(sol) =
                ham.solve_reference_davidson(comm, &cur_u, cur_hx.as_ref(), polish_opts)
            {
                total_iters += sol.iterations;
                total_h_cols += sol.h_columns;
                total_restarts += sol.restarts;
                cur_u = sol.eigenvectors_local;
                cur_hx = Some(sol.hx_local);
                last_evals = sol.eigenvalues;
                last_residuals = sol.residuals;
            }
            let after_res = last_residuals
                .iter()
                .take(req_bands)
                .copied()
                .fold(0.0_f64, f64::max);
            if after_res > res_tol
                && let Some(hx_ref) = cur_hx.as_ref()
            {
                let polished = ham
                    .polish_residuals(
                        comm,
                        &cur_u,
                        hx_ref,
                        &last_evals,
                        req_bands,
                        res_tol,
                        max_iter.max(80),
                    )
                    .map_err(mb_err)?;
                total_iters += polished.iterations;
                total_h_cols += polished.h_columns;
                total_restarts += polished.restarts;
                cur_u = polished.eigenvectors_local;
                last_evals = polished.eigenvalues;
                last_residuals = polished.residuals;
            }
        }
    }

    let u_mixed = ham.gather_global_rows(comm, &cur_u).map_err(mb_err)?;
    Ok(KSolvePack {
        evals: last_evals,
        residuals: last_residuals,
        u_mixed,
        u_local: Some(cur_u),
        iters: total_iters,
        h_columns: total_h_cols,
        restarts: total_restarts,
    })
}

#[allow(clippy::too_many_arguments)]
fn solve_all_k_points<K: Collective>(
    comm: &K,
    mb_hams: &mut [ActiveMbHam],
    start_bases: &[ComplexMatrix],
    nbands: usize,
    occupied: usize,
    first_step: bool,
    eig_tol: f64,
    max_iter: usize,
    strict_residual_tol: Option<f64>,
    warm: &[Option<ComplexMatrix>],
) -> Result<Vec<KSolvePack>, ScfError> {
    let nk = mb_hams.len();
    let mut out = Vec::with_capacity(nk);
    for (ik, mb) in mb_hams.iter_mut().enumerate() {
        let pack = match mb {
            ActiveMbHam::Serial(h) => solve_single_k(
                h,
                &start_bases[ik],
                warm[ik].as_ref(),
                nbands,
                occupied,
                first_step,
                eig_tol,
                max_iter,
                strict_residual_tol,
            )?,
            ActiveMbHam::Distributed { ham, .. } => solve_single_k_distributed(
                comm,
                ham,
                &start_bases[ik],
                warm[ik].as_ref(),
                nbands,
                occupied,
                first_step,
                eig_tol,
                max_iter,
                strict_residual_tol,
            )?,
        };
        out.push(pack);
    }
    Ok(out)
}

struct MapEval {
    packs: Vec<KSolvePack>,
    occupations_per_k: Vec<Vec<f64>>,
    fd_eval: Option<Evaluation>,
    n_out: Array3<f64>,
    audit: EnergyAudit,
    hub_out: Option<HubbardOutput>,
    max_eig_res: f64,
    timings: PhaseTimings,
}

type DensitySlot = std::sync::Mutex<Option<Result<Vec<f64>, ScfError>>>;

/// Exact orbital-density accumulation $\rho(\mathbf{r}) = \frac{1}{\Omega} \sum_b w_b |\psi_b(\mathbf{r})|^2$
/// using pruned augmentation-sphere inverse FFTs parallelized across `pool`.
/// Mathematically identical to `density::from_orbitals` to machine precision (~1e-15).
#[allow(clippy::too_many_arguments)]
fn accumulate_orbital_density_parallel(
    psi_aug: &ComplexMatrix,
    weights: &[f64],
    grid: &FftGridSpec,
    volume: f64,
    pool: &WorkerPool,
    threads: usize,
    fft_serial: &mut FftPlan3d,
    n_out: &mut Array3<f64>,
) -> Result<(), ScfError> {
    let dims = grid.dims();
    let n_grid = dims[0] * dims[1] * dims[2];
    let g_to_fft = grid.g_to_fft();
    let active: Vec<(usize, f64)> = weights
        .iter()
        .enumerate()
        .filter_map(|(b, &w)| (w > 0.0).then_some((b, w)))
        .collect();
    if active.is_empty() {
        return Ok(());
    }
    let pattern = SpherePattern::from_indices(dims, g_to_fft)
        .map_err(|e| ScfError::Numerical(format!("density sphere pattern: {e}")))?;
    let inv_vol = 1.0 / volume;
    let w_count = threads.min(active.len()).max(1);

    if w_count <= 1 {
        let mut rec = Array3::zeros(dims);
        let mut real = Array3::zeros(dims);
        let out_slice = n_out
            .as_slice_mut()
            .ok_or(ScfError::InvalidInput("noncontiguous density"))?;
        for &(b, w) in &active {
            rec.fill(Complex64::default());
            let col = psi_aug.column(b);
            for (&idx, &c) in g_to_fft.iter().zip(col) {
                rec[idx] = c;
            }
            fft_serial
                .to_real_pruned(&rec, &pattern, &mut real)
                .map_err(|e| ScfError::Numerical(format!("density fft: {e}")))?;
            let pref = w * inv_vol;
            for (dst, z) in out_slice
                .iter_mut()
                .zip(real.as_slice().expect("contiguous"))
            {
                *dst += pref * z.norm_sqr();
            }
        }
        return Ok(());
    }

    let chunk = active.len().div_ceil(w_count);
    let partials: Vec<DensitySlot> = (0..w_count).map(|_| std::sync::Mutex::new(None)).collect();
    let run_chunk = |idx: usize| -> Result<Vec<f64>, ScfError> {
        let s = idx * chunk;
        let e = (s + chunk).min(active.len());
        let mut local = vec![0.0_f64; n_grid];
        if s >= e {
            return Ok(local);
        }
        let mut fft = FftPlan3d::new(dims)
            .map_err(|er| ScfError::Numerical(format!("density fft plan: {er}")))?;
        let mut rec = Array3::zeros(dims);
        let mut real = Array3::zeros(dims);
        for &(b, w) in &active[s..e] {
            rec.fill(Complex64::default());
            let col = psi_aug.column(b);
            for (&idx_g, &c) in g_to_fft.iter().zip(col) {
                rec[idx_g] = c;
            }
            fft.to_real_pruned(&rec, &pattern, &mut real)
                .map_err(|er| ScfError::Numerical(format!("density fft: {er}")))?;
            let pref = w * inv_vol;
            for (dst, z) in local.iter_mut().zip(real.as_slice().expect("contiguous")) {
                *dst += pref * z.norm_sqr();
            }
        }
        Ok(local)
    };
    pool.install(|| {
        fn run_range<F>(first: usize, last: usize, partials: &[DensitySlot], f: &F)
        where
            F: Fn(usize) -> Result<Vec<f64>, ScfError> + Sync,
        {
            if last - first == 1 {
                *partials[first].lock().expect("lock") = Some(f(first));
            } else {
                let mid = first + (last - first) / 2;
                WorkerPool::join(
                    || run_range(first, mid, partials, f),
                    || run_range(mid, last, partials, f),
                );
            }
        }
        run_range(0, w_count, &partials, &run_chunk);
    });

    let out_slice = n_out
        .as_slice_mut()
        .ok_or(ScfError::InvalidInput("noncontiguous density"))?;
    for slot in partials {
        let local = slot.into_inner().expect("unlock").expect("filled")?;
        for (dst, &val) in out_slice.iter_mut().zip(&local) {
            *dst += val;
        }
    }
    Ok(())
}

struct SerialFields {
    ionic_real: Array3<f64>,
    ionic_g: Array3<Complex64>,
    g2_aug: Array3<f64>,
    core_density: Option<Array3<f64>>,
}

#[allow(clippy::too_many_arguments)]
fn evaluate_ks_map<K: Collective>(
    comm: &K,
    cell: &Cell,
    options: &ScfOptions,
    points: &[KPoint],
    bases_aug: &[PlaneWaveBasis],
    grids_aug: &[FftGridSpec],
    mb_hams: &mut [ActiveMbHam],
    start_bases: &[ComplexMatrix],
    serial_fields: Option<&SerialFields>,
    ewald_total: f64,
    n_in: &Array3<f64>,
    nbands: usize,
    occupied: usize,
    first_step: bool,
    electrons: f64,
    fixed_occ: Option<&[f64]>,
    fd_theta: Option<f64>,
    eig_tol: f64,
    strict_residual_tol: Option<f64>,
    full_audit: bool,
    warm: &[Option<ComplexMatrix>],
    pool: &WorkerPool,
    threads: usize,
    fft: &mut FftPlan3d,
    xc_scratch: &mut Array3<f64>,
    mut dist_fields: Option<&mut DistFieldState>,
    symmetry: Option<&mut MixedBasisSymmetry>,
    iteration: usize,
    is_verification: bool,
    mut hubbard: Option<&mut MixedBasisHubbard>,
) -> Result<MapEval, ScfError> {
    let dims = grids_aug[0].dims();
    let volume = cell.volume_bohr3();
    let dv = volume / (dims[0] * dims[1] * dims[2]) as f64;
    let mut timings = PhaseTimings::default();
    let nk = points.len();

    enum InputFields {
        Serial {
            h_in: hartree::HartreeGrid,
            xc_in: dft_physics::xc::XcGrid,
        },
        Distributed {
            n_in_planes: Vec<f64>,
            eval: DistFieldEval,
        },
    }

    let t0 = Instant::now();
    let (in_fields, v_eff) = if let Some(df) = dist_fields.as_deref_mut() {
        let n_in_planes = df.slice_planes(n_in)?;
        let f_in = df.evaluate_fields(comm, cell, options, &n_in_planes, electrons)?;
        let v_eff_planes: Vec<f64> = df
            .ionic_planes
            .iter()
            .zip(&f_in.vh_planes)
            .zip(&f_in.vxc_planes)
            .map(|((&vi, &vh), &vx)| vi + vh + vx)
            .collect();
        let v_eff = df.fields.gather(comm, &v_eff_planes)?;
        (
            InputFields::Distributed {
                n_in_planes,
                eval: f_in,
            },
            v_eff,
        )
    } else {
        let sf = serial_fields.expect("serial fields present when dist_fields is None");
        let h_in = if dft_numerics::switches::on(dft_numerics::switches::Id::XC_SCREEN_NEGATIVE) {
            hartree::evaluate_signed_compensated_with_g2(n_in, &sf.g2_aug, volume, fft)?
        } else {
            hartree::evaluate_compensated(n_in, cell, fft)?
        };
        let xc_in =
            options.evaluate_xc(n_in, sf.core_density.as_ref(), xc_scratch, cell, fft, None)?;
        let mut v_eff = Array3::zeros(dims);
        for (((dst, &v_ion), &v_h), &v_xc) in v_eff
            .iter_mut()
            .zip(&sf.ionic_real)
            .zip(&h_in.potential)
            .zip(&xc_in.potential)
        {
            *dst = v_ion + v_h.re + v_xc;
        }
        (InputFields::Serial { h_in, xc_in }, v_eff)
    };

    if nk == 1
        && let ActiveMbHam::Serial(h) = &mut mb_hams[0]
    {
        h.set_local_potential(v_eff).map_err(mb_err)?;
    } else {
        for mb in mb_hams.iter_mut() {
            match mb {
                ActiveMbHam::Serial(h) => {
                    h.set_local_potential(v_eff.clone()).map_err(mb_err)?;
                }
                ActiveMbHam::Distributed { ham, .. } => {
                    ham.set_local_potential(comm, &v_eff).map_err(mb_err)?;
                }
            }
        }
    }
    if let Some(hub) = hubbard.as_deref_mut() {
        hub.prepare(mb_hams)?;
    }
    timings.potential = t0.elapsed();

    let t1 = Instant::now();
    let packs = solve_all_k_points(
        comm,
        mb_hams,
        start_bases,
        nbands,
        occupied,
        first_step,
        eig_tol,
        options.davidson_max_iterations.max(20),
        strict_residual_tol,
        warm,
    )?;
    timings.diagonalization = t1.elapsed();

    let k_weights: Vec<f64> = points.iter().map(|p| p.weight).collect();
    let (occupations_per_k, fd_eval) = if let Some(theta) = fd_theta {
        let mut flat_e = Vec::with_capacity(nk * nbands);
        for p in &packs {
            flat_e.extend_from_slice(&p.evals);
        }
        let mut flat_occ = vec![0.0_f64; nk * nbands];
        let layout = Layout {
            capacities: &[2.0],
            weights: &k_weights,
            bands: nbands,
        };
        let eval = FermiDirac::new(theta)
            .evaluate(layout, &flat_e, electrons, Constraint::Total, &mut flat_occ)
            .map_err(|e| ScfError::Numerical(e.to_string()))?;
        let occ_k: Vec<Vec<f64>> = flat_occ.chunks(nbands).map(|c| c.to_vec()).collect();
        (occ_k, Some(eval))
    } else {
        let occ = fixed_occ.expect("fixed occupations");
        (vec![occ.to_vec(); nk], None)
    };

    let hub_out = if let Some(hub) = hubbard.as_deref() {
        Some(hub.accumulate_output(&packs, points, &occupations_per_k)?)
    } else {
        None
    };

    let t2 = Instant::now();
    let mut local_n_out = Array3::zeros(dims);
    let mut local_kinetic_sum = 0.0_f64;
    let mut local_nonlocal_sum = 0.0_f64;
    let mut dist_nonlocal_sum = 0.0_f64;
    let ranks = comm.size();
    let rank = comm.rank();

    for ik in 0..nk {
        let w_k = points[ik].weight;
        let occ = &occupations_per_k[ik];
        let active: Vec<(usize, f64)> = occ
            .iter()
            .enumerate()
            .filter_map(|(b, &f)| (f > 0.0).then_some((b, f)))
            .collect();
        if active.is_empty() {
            continue;
        }
        // Collective distributed nonlocal audit (uses owned aug rows on ALL ranks!).
        if full_audit
            && let ActiveMbHam::Distributed {
                ham,
                nl_aug,
                aug_range,
            } = &mb_hams[ik]
        {
            let active_w: Vec<(usize, f64)> = active.iter().map(|&(b, f)| (b, f * w_k)).collect();
            dist_nonlocal_sum += nonlocal_expectation_distributed(
                comm,
                nl_aug,
                aug_range.clone(),
                ham.space(),
                &packs[ik].u_mixed,
                &active_w,
            )
            .map_err(mb_err)?;
        }

        let (mine_start, mine_end) = if ranks > 1 {
            let counts = dft_mpi::block_counts(active.len(), ranks);
            let disps = dft_mpi::block_displacements(&counts);
            (disps[rank], disps[rank] + counts[rank])
        } else {
            (0, active.len())
        };
        let mine = &active[mine_start..mine_end];
        let local_k_res = (|| -> Result<(), ScfError> {
            if mine.is_empty() {
                return Ok(());
            }
            let n_m = mb_hams[ik].space().n_mixed();
            let mut u_mine = ComplexMatrix::zeros(n_m, mine.len())
                .map_err(|e| ScfError::Numerical(e.to_string()))?;
            for (loc, &(b, _)) in mine.iter().enumerate() {
                u_mine
                    .column_mut(loc)
                    .copy_from_slice(packs[ik].u_mixed.column(b));
            }
            let psi_mine = mb_hams[ik].lift_block(&u_mine).map_err(mb_err)?;
            let weights_mine: Vec<f64> = mine.iter().map(|&(_, f)| f * w_k).collect();
            accumulate_orbital_density_parallel(
                &psi_mine,
                &weights_mine,
                &grids_aug[ik],
                volume,
                pool,
                threads,
                fft,
                &mut local_n_out,
            )?;

            if full_audit {
                let occ_mine: Vec<f64> = mine.iter().map(|&(_, f)| f).collect();
                let cols_mine: Vec<Vec<Complex64>> = (0..mine.len())
                    .map(|j| psi_mine.column(j).to_vec())
                    .collect();
                local_kinetic_sum +=
                    w_k * kinetic::energy(&bases_aug[ik], &cols_mine, &occ_mine)?.0;

                if matches!(mb_hams[ik], ActiveMbHam::Serial(_)) {
                    let nl = mb_hams[ik].nl_aug();
                    let band_slices: Vec<&[Complex64]> =
                        cols_mine.iter().map(Vec::as_slice).collect();
                    let mut nl_vals = vec![0.0_f64; mine.len()];
                    nl.expectation_values(&band_slices, &mut nl_vals)?;
                    for (&occ_b, &nl_b) in occ_mine.iter().zip(&nl_vals) {
                        local_nonlocal_sum += w_k * occ_b * nl_b;
                    }
                }
            }
            Ok(())
        })();
        agree_local_result(comm, local_k_res, "mixed_basis orbital density")?;
    }

    let mut n_out = if ranks > 1 {
        let local_slice = local_n_out
            .as_slice()
            .ok_or(ScfError::InvalidInput("noncontiguous density"))?;
        let mut global_vec = vec![0.0_f64; local_slice.len()];
        comm.tree_sum_f64(local_slice, &mut global_vec)
            .map_err(|e| ScfError::Numerical(format!("mixed_basis density sum: {e}")))?;
        Array3::from_shape_vec(dims, global_vec).map_err(|e| ScfError::Numerical(e.to_string()))?
    } else {
        local_n_out
    };
    if let Some(sym) = symmetry {
        sym.apply(&mut n_out, fft, iteration, is_verification)?;
    }
    timings.density = t2.elapsed();

    let t3 = Instant::now();
    let mut band_sum = 0.0_f64;
    let mut eig_bound = 0.0_f64;
    let mut max_eig_res = 0.0_f64;
    for ik in 0..nk {
        let w_k = points[ik].weight;
        let occ = &occupations_per_k[ik];
        for ((&occ_b, &eval_b), &res_b) in occ
            .iter()
            .zip(&packs[ik].evals)
            .zip(&packs[ik].residuals)
            .take(nbands)
        {
            band_sum += w_k * occ_b * eval_b;
            eig_bound += w_k * occ_b * res_b;
            if occ_b > 1e-10 {
                max_eig_res = max_eig_res.max(res_b);
            }
        }
    }

    let (h_in_e, xc_in_e, xc_in_vint) = match &in_fields {
        InputFields::Serial { h_in, xc_in } => {
            (h_in.energy.0, xc_in.energy.0, xc_in.potential_integral.0)
        }
        InputFields::Distributed { eval, .. } => (
            eval.hartree_energy,
            eval.xc_energy,
            eval.xc_potential_integral,
        ),
    };
    let harris_foulkes = band_sum - h_in_e + xc_in_e - xc_in_vint + ewald_total;

    let mut audit = match (in_fields, dist_fields) {
        (
            InputFields::Distributed {
                n_in_planes,
                eval: f_in,
            },
            Some(df),
        ) => {
            let n_out_planes = df.slice_planes(&n_out)?;
            let dc_local = dv
                * n_out_planes
                    .iter()
                    .zip(&f_in.vh_planes)
                    .zip(&f_in.vxc_planes)
                    .map(|((&n, &h), &x)| n * (h + x))
                    .sum::<f64>();
            if full_audit {
                let f_out = df.evaluate_fields(comm, cell, options, &n_out_planes, electrons)?;
                let local_e_part = dv
                    * n_out_planes
                        .iter()
                        .zip(&df.ionic_planes)
                        .map(|(&n, &vi)| n * vi)
                        .sum::<f64>();
                let charge_part = dv * n_out_planes.iter().sum::<f64>();
                let linear_h_part = dv
                    * n_out_planes
                        .iter()
                        .zip(&n_in_planes)
                        .zip(&f_in.vh_planes)
                        .map(|((&o, &i), &h)| (o - i) * h)
                        .sum::<f64>();
                let linear_x_part = dv
                    * n_out_planes
                        .iter()
                        .zip(&n_in_planes)
                        .zip(&f_in.vxc_planes)
                        .map(|((&o, &i), &x)| (o - i) * x)
                        .sum::<f64>();
                let mut sums = [0.0_f64; 6];
                comm.tree_sum_f64(
                    &[
                        dc_local,
                        local_e_part,
                        charge_part,
                        linear_h_part,
                        linear_x_part,
                        local_kinetic_sum,
                    ],
                    &mut sums,
                )
                .map_err(|e| ScfError::Numerical(format!("mixed_basis audit sum: {e}")))?;
                let [
                    double_counting,
                    local,
                    charge,
                    linear_h,
                    linear_x,
                    kinetic_sum,
                ] = sums;
                let band_form = band_sum - double_counting
                    + f_out.hartree_energy
                    + f_out.xc_energy
                    + ewald_total;
                let rh = f_out.hartree_energy - f_in.hartree_energy - linear_h;
                let rx = f_out.xc_energy - f_in.xc_energy - linear_x;
                EnergyAudit {
                    xc_floor: None,
                    hubbard: None,
                    paw: None,
                    nlcc: f_out.nlcc,
                    solvation: None,
                    embedding: None,
                    kinetic: kinetic_sum,
                    local,
                    local_zero_mode: charge * df.ionic_g0,
                    nonlocal: dist_nonlocal_sum,
                    hartree: f_out.hartree_energy,
                    xc: f_out.xc_energy,
                    ewald: ewald_total,
                    band_sum,
                    double_counting,
                    band_form,
                    harris_foulkes,
                    functional_difference_bound: rh.abs() + rx.abs() + eig_bound,
                }
            } else {
                let charge_part = dv * n_out_planes.iter().sum::<f64>();
                let mut sums = [0.0_f64; 2];
                comm.tree_sum_f64(&[dc_local, charge_part], &mut sums)
                    .map_err(|e| ScfError::Numerical(format!("mixed_basis audit sum: {e}")))?;
                let [double_counting, charge] = sums;
                EnergyAudit {
                    xc_floor: None,
                    hubbard: None,
                    paw: None,
                    nlcc: None,
                    solvation: None,
                    embedding: None,
                    kinetic: 0.0,
                    local: harris_foulkes - ewald_total - f_in.hartree_energy - f_in.xc_energy,
                    local_zero_mode: charge * df.ionic_g0,
                    nonlocal: 0.0,
                    hartree: f_in.hartree_energy,
                    xc: f_in.xc_energy,
                    ewald: ewald_total,
                    band_sum,
                    double_counting,
                    band_form: harris_foulkes,
                    harris_foulkes,
                    functional_difference_bound: eig_bound,
                }
            }
        }
        (InputFields::Serial { h_in, xc_in }, _) => {
            let sf = serial_fields.expect("serial fields present");
            if full_audit {
                let h_out = hartree::evaluate_compensated(&n_out, cell, fft)?;
                let xc_out = options.evaluate_xc(
                    &n_out,
                    sf.core_density.as_ref(),
                    xc_scratch,
                    cell,
                    fft,
                    None,
                )?;
                let local = local_energy(&n_out, &sf.ionic_g, volume, fft)?;
                let charge = n_out.sum() * dv;
                let double_counting = dv
                    * n_out
                        .iter()
                        .zip(&h_in.potential)
                        .zip(&xc_in.potential)
                        .map(|((&n, h), &x)| n * (h.re + x))
                        .sum::<f64>();
                let band_form =
                    band_sum - double_counting + h_out.energy.0 + xc_out.energy.0 + ewald_total;

                let linear_h = dv
                    * n_out
                        .iter()
                        .zip(n_in)
                        .zip(&h_in.potential)
                        .map(|((&o, &i), h)| (o - i) * h.re)
                        .sum::<f64>();
                let linear_x = dv
                    * n_out
                        .iter()
                        .zip(n_in)
                        .zip(&xc_in.potential)
                        .map(|((&o, &i), &x)| (o - i) * x)
                        .sum::<f64>();
                let rh = h_out.energy.0 - h_in.energy.0 - linear_h;
                let rx = xc_out.energy.0 - xc_in.energy.0 - linear_x;

                EnergyAudit {
                    xc_floor: None,
                    hubbard: None,
                    paw: None,
                    nlcc: core_ledger(sf.core_density.as_ref(), &n_out, &xc_out, volume),
                    solvation: None,
                    embedding: None,
                    kinetic: local_kinetic_sum,
                    local,
                    local_zero_mode: charge * sf.ionic_g[[0, 0, 0]].re,
                    nonlocal: local_nonlocal_sum,
                    hartree: h_out.energy.0,
                    xc: xc_out.energy.0,
                    ewald: ewald_total,
                    band_sum,
                    double_counting,
                    band_form,
                    harris_foulkes,
                    functional_difference_bound: rh.abs() + rx.abs() + eig_bound,
                }
            } else {
                let double_counting = dv
                    * n_out
                        .iter()
                        .zip(&h_in.potential)
                        .zip(&xc_in.potential)
                        .map(|((&n, h), &x)| n * (h.re + x))
                        .sum::<f64>();
                EnergyAudit {
                    xc_floor: None,
                    hubbard: None,
                    paw: None,
                    nlcc: None,
                    solvation: None,
                    embedding: None,
                    kinetic: 0.0,
                    local: harris_foulkes - ewald_total - h_in.energy.0 - xc_in.energy.0,
                    local_zero_mode: (n_out.sum() * dv) * sf.ionic_g[[0, 0, 0]].re,
                    nonlocal: 0.0,
                    hartree: h_in.energy.0,
                    xc: xc_in.energy.0,
                    ewald: ewald_total,
                    band_sum,
                    double_counting,
                    band_form: harris_foulkes,
                    harris_foulkes,
                    functional_difference_bound: eig_bound,
                }
            }
        }
        _ => unreachable!("InputFields variant always matches dist_fields presence"),
    };
    if let (Some(hub), Some(h_out)) = (hubbard.as_deref(), hub_out.as_ref())
        && hub.active
    {
        if !full_audit {
            audit.local += h_out.ledger.input_energy_ha
                - h_out.ledger.input_band_term_ha
                - h_out.ledger.energy_ha;
        }
        RefHubbard::patch_energy(&h_out.ledger, &mut audit);
    }
    if ![
        audit.total_hartree(),
        audit.band_sum,
        audit.double_counting,
        audit.band_form,
        audit.harris_foulkes,
        audit.functional_difference_bound,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(ScfError::NonFinite);
    }
    timings.energy = t3.elapsed();

    Ok(MapEval {
        packs,
        occupations_per_k,
        fd_eval,
        n_out,
        audit,
        hub_out,
        max_eig_res,
        timings,
    })
}

/// Top-level mixed-basis SCF entry point dispatched from `refscf::api::run_request`.
pub(crate) async fn run_request<K: Collective>(
    input: StartInput<'_>,
    request: &mut Request,
    comm: &K,
    boundary: &crate::refscf::stepper::Boundary,
) -> Result<Run, ScfError> {
    let total_start = Instant::now();
    validate_request(&input, request)?;
    if matches!(
        request.policy.as_ref(),
        Some(electronic::Policy::FixedSpin(_) | electronic::Policy::SpinFermiDirac { .. })
    ) {
        return spin::run_request(input, request, comm, boundary).await;
    }

    let options = input.options;
    let mb_cfg = options
        .mixed_basis
        .as_deref()
        .ok_or(ScfError::InvalidInput("mixed_basis configuration missing"))?;
    let cell = input.cell;
    let atoms = input.atoms;
    let potentials = input.potentials;

    // Validate k-points and optional prepared symmetry.
    // Match `refscf::api::run_request`: when prepared symmetry is supplied (for
    // example from `checkpoint_io::ReferenceContext`, which populates `request.points`
    // with the full mesh), solve on the IBZ points owned by `sym`.
    let points: Vec<KPoint> = request
        .symmetry
        .as_ref()
        .map_or_else(|| request.points.clone(), |sym| sym.points().to_vec());
    dft_geometry::kpoints::validate(&points).map_err(|e| ScfError::Numerical(e.to_string()))?;
    if let Some(sym) = request.symmetry.as_ref() {
        sym.validate(&input, &points)?;
    }

    // Check UPF functional compatibility unless overridden.
    if !options.allow_functional_override {
        for sp in potentials {
            if !options.functional.matches_upf(sp.potential.functional()) {
                return Err(ScfError::InvalidInput(
                    "pseudopotential functional does not match requested xc functional",
                ));
            }
        }
    }

    let PreparedAtoms {
        positions,
        mb_species,
        ions,
        electrons,
    } = build_species_and_positions(cell, atoms, potentials)?;
    let grouped_data = grouped_species_and_map(atoms, &positions, potentials)?;
    let species = grouped_data.as_species();

    // Determine occupation policy & band count.
    let policy = request.policy.take();
    let (fd_theta, mut nbands, fd_band_cap, fixed_occ) = match &policy {
        None => {
            let n_int = electrons.round();
            if (electrons - n_int).abs() > 1e-10 || !(n_int as usize).is_multiple_of(2) {
                return Err(ScfError::InvalidInput(
                    "mixed_basis fixed occupations require an even integer number of valence electrons; use Fermi-Dirac smearing for odd/metallic cells",
                ));
            }
            let occupied = (n_int as usize) / 2;
            let nb = options.bands.unwrap_or(occupied + options.extra_bands);
            if nb < occupied {
                return Err(ScfError::InvalidInput(
                    "mixed_basis: band count is smaller than occupied band count",
                ));
            }
            let mut occ = vec![0.0_f64; nb];
            for v in occ.iter_mut().take(occupied) {
                *v = 2.0;
            }
            (None, nb, nb, Some(occ))
        }
        Some(electronic::Policy::FermiDirac { theta_ha, band_cap }) => {
            let nb = if let Some(explicit) = options.bands {
                explicit.min(*band_cap)
            } else {
                electronic::BandGrowth::automatic_initial(electrons / 2.0).min(*band_cap)
            };
            if 2.0 * (nb as f64) <= electrons {
                return Err(ScfError::InvalidInput(
                    "mixed_basis Fermi-Dirac: 2 * bands must strictly exceed electron count",
                ));
            }
            (Some(*theta_ha), nb, *band_cap, None)
        }
        Some(_) => unreachable!("validated above"),
    };

    let threads = options.threads.max(1);
    let pool = WorkerPool::new(threads)
        .map_err(|e| ScfError::Numerical(format!("mixed_basis worker pool: {e}")))?;
    let use_distributed = comm.size() > 1;

    // Build augmentation density sphere, FFT grid (symmetry-compatible when symmetry is active),
    // ionic local potential, NLCC core, and Ewald.
    let density_basis_aug = basis_at_cutoff(options, cell, [0.0; 3], 4.0 * mb_cfg.ecut_aug_ha)?;
    let mut base_dims = FftGridSpec::new(
        &density_basis_aug,
        &density_basis_aug,
        options.grid_override,
    )?
    .dims();
    if options.grid_override.is_none() {
        for point in &points {
            let b_aug = PlaneWaveBasis::at_k(cell, Hartree(mb_cfg.ecut_aug_ha), point.fractional)?;
            let d = FftGridSpec::new(&b_aug, &density_basis_aug, None)?.dims();
            for a in 0..3 {
                base_dims[a] = base_dims[a].max(d[a]);
            }
        }
    }
    let dims = if let Some(sym) = request.symmetry.as_ref() {
        let ops = sym.operations(options.crystal_density_group);
        if options.grid_override.is_some() {
            if !crate::model::grid_supports(base_dims, ops) {
                return Err(ScfError::InvalidInput(
                    "reference symmetry: incompatible explicit FFT grid",
                ));
            }
            if crate::model::needs_potential_projection(base_dims, ops) {
                return Err(ScfError::InvalidInput(
                    "mixed_basis symmetry requires a grid-permuting FFT grid (omit basis.fft_grid or use GRID_INCOMPATIBLE_OPS=drop)",
                ));
            }
            base_dims
        } else {
            dft_geometry::symmetry::compatible_fft_grid(base_dims, ops)
                .map_err(|e| ScfError::Numerical(e.to_string()))?
        }
    } else {
        base_dims
    };
    let density_grid_aug = FftGridSpec::new(&density_basis_aug, &density_basis_aug, Some(dims))?;
    let n_grid = dims[0] * dims[1] * dims[2];
    let volume = cell.volume_bohr3();
    let dv = volume / n_grid as f64;

    // Smooth 4 * ecut_pw density sphere for alias-free exact H_{PW,PW} evaluation.
    // A 1 + 1e-10 margin absorbs floating-point cutoff tolerance on boundary G1 - G2 differences.
    let density_basis_smooth = basis_at_cutoff(
        options,
        cell,
        [0.0; 3],
        4.0 * options.cutoff_hartree * (1.0 + 1e-10),
    )?;
    let smooth_dims = if options.grid_override.is_none() {
        match FftGridSpec::new(&density_basis_smooth, &density_basis_smooth, None) {
            Ok(g) if (0..3).all(|a| g.dims()[a] <= dims[a]) => g.dims(),
            _ => dims,
        }
    } else {
        dims
    };

    let mut fft = FftPlan3d::new(dims)?;
    let ewald_energy = ewald::energy(cell, &ions, EwaldOptions::default())?;

    let (serial_fields, mut dist_fields, mut n_in, density_start_kind) = if use_distributed {
        let (df, init) = DistFieldState::new_distributed_initial(
            comm,
            cell,
            dims,
            mb_cfg.ecut_aug_ha,
            options,
            &density_basis_aug,
            &density_grid_aug,
            &species,
            electrons,
            true,
        )?;
        let (n0, kind) = init.expect("initial density built");
        (None, Some(df), n0, kind)
    } else {
        let g2_aug = hartree::squared_frequencies(cell, dims)?;
        let ionic_g_vec = ionic_local(&density_basis_aug, volume, &species)?;
        let ionic_g = density_grid_aug.scatter(&ionic_g_vec)?;
        let mut ionic_real_c = Array3::zeros(dims);
        fft.to_real(&ionic_g, &mut ionic_real_c)?;
        let ionic_real = ionic_real_c.mapv(|z| z.re);
        let core_density = density::core_density(
            &density_basis_aug,
            &density_grid_aug,
            volume,
            &species,
            &mut fft,
        )?;
        let (n0, kind) = build_initial_density(
            options,
            &density_basis_aug,
            &density_grid_aug,
            volume,
            &species,
            electrons,
            &mut fft,
        )?;
        (
            Some(SerialFields {
                ionic_real,
                ionic_g,
                g2_aug,
                core_density,
            }),
            None,
            n0,
            kind,
        )
    };

    let mut mb_sym = if let Some(sym) = request.symmetry.as_ref() {
        let ops = sym.operations(options.crystal_density_group);
        let mut s = MixedBasisSymmetry::new(
            &density_basis_aug,
            &density_grid_aug,
            ops,
            points.len(),
            volume,
            options.max_iterations.max(1),
        )?;
        s.check_start(&n_in, &mut fft)?;
        Some(s)
    } else {
        None
    };

    // Build per-k mixed-basis spaces, exact block-decomposed Hamiltonians, and atomic start bases.
    let mut bases_pw = Vec::with_capacity(points.len());
    let mut bases_aug = Vec::with_capacity(points.len());
    let mut grids_aug = Vec::with_capacity(points.len());
    let mut mb_hams = Vec::with_capacity(points.len());
    let mut start_bases = Vec::with_capacity(points.len());
    let mut k_reports: Vec<MixedBasisKReport> = Vec::with_capacity(points.len());
    let mut used_atomic_start = true;

    // Cross-k radial transform table acceleration is restricted strictly to energy-only multi-k
    // Pswfc runs: force, stress, Pulay-assessment, strain-reference, and relaxation requests keep
    // direct radial quadrature for both SCF and derivatives to avoid table-vs-direct AO gauge
    // mismatch in Pulay forces/stress (#141 / #203).
    let energy_only_request = !request.derivatives.forces
        && !request.derivatives.stress
        && matches!(
            request.derivatives.pulay_assessment,
            crate::stress::PulayAssessmentMode::Off
        )
        && options.strain_reference.is_none();
    let radial_cache = if energy_only_request
        && points.len() > 1
        && matches!(mb_cfg.enrichment, AoEnrichmentMode::Pswfc)
    {
        Some(
            MixedBasisRadialCache::build_distributed(
                comm,
                &mb_species,
                (2.0 * mb_cfg.ecut_aug_ha).sqrt() * 1.02,
            )
            .map_err(mb_err)?,
        )
    } else {
        None
    };

    for point in &points {
        let basis_pw = basis_at_cutoff(options, cell, point.fractional, options.cutoff_hartree)?;
        let basis_aug = basis_at_cutoff(options, cell, point.fractional, mb_cfg.ecut_aug_ha)?;
        let grid_aug = FftGridSpec::new(&basis_aug, &density_basis_aug, Some(dims))?;
        let space = MixedBasisSpace::new_distributed_with_radial_cache(
            comm,
            cell,
            &basis_pw,
            &basis_aug,
            atoms,
            &mb_species,
            mb_cfg,
            radial_cache.as_ref(),
        )
        .map_err(mb_err)?;
        if nbands > space.n_mixed() {
            return Err(ScfError::InvalidInput(
                "mixed_basis: requested bands exceed mixed-basis dimension",
            ));
        }
        let start_cols = fd_band_cap.min(space.n_mixed()).max(nbands);
        let (start_basis, atomic_ok) = space
            .build_atomic_start_basis_distributed_with_radial_cache(
                comm,
                cell,
                &basis_pw,
                atoms,
                &mb_species,
                start_cols,
                radial_cache.as_ref(),
            )
            .map_err(mb_err)?;
        used_atomic_start &= atomic_ok;

        k_reports.push(space.report());

        // Build exact block-decomposed operator (H_{PW,PW} on smooth 4*ecut_pw grid,
        // H_{PW,AO}/H_{AO,AO} cached once per SCF step). Fall back to aug grid if
        // smooth_dims fails alias-free validation on a skewed k-point.
        let use_smooth = smooth_dims != dims
            && FftGridSpec::new(&basis_pw, &density_basis_smooth, Some(smooth_dims)).is_ok()
            && dft_basis::GridTransfer::new(&density_basis_smooth, smooth_dims, dims).is_ok()
            && {
                let mut min_m = [i32::MAX; 3];
                let mut max_m = [i32::MIN; 3];
                for g in basis_pw.momenta() {
                    for a in 0..3 {
                        min_m[a] = min_m[a].min(g.miller[a]);
                        max_m[a] = max_m[a].max(g.miller[a]);
                    }
                }
                basis_pw.momenta().is_empty()
                    || (0..3).all(|a| {
                        let span = (i64::from(max_m[a]) - i64::from(min_m[a])) as usize;
                        2 * span < smooth_dims[a]
                    })
            };
        let (pw_dims, pw_density_basis) = if use_smooth {
            (smooth_dims, &density_basis_smooth)
        } else {
            (dims, &density_basis_aug)
        };
        let grid_pw = FftGridSpec::new(&basis_pw, pw_density_basis, Some(pw_dims))?;
        let active_ham = if use_distributed {
            let (nl_pw, nl_aug, aug_range) = agree_local_result(
                comm,
                (|| -> Result<_, ScfError> {
                    let owned_pw = owned_pw_rows_for_grid(&grid_pw, comm.rank(), comm.size())
                        .map_err(mb_err)?;
                    let nl_pw = NonlocalOperator::new_owned_rows_only_with_rule(
                        &basis_pw,
                        volume,
                        &species,
                        options.radial_even_rule,
                        &owned_pw,
                    )?;
                    let aug_range =
                        owned_aug_rows_range(basis_aug.vectors().len(), comm.rank(), comm.size());
                    let my_aug_rows: Vec<usize> = aug_range.clone().collect();
                    let nl_aug = NonlocalOperator::new_owned_rows_only_with_rule(
                        &basis_aug,
                        volume,
                        &species,
                        options.radial_even_rule,
                        &my_aug_rows,
                    )?;
                    Ok((nl_pw, nl_aug, aug_range))
                })(),
                "mixed_basis owned nonlocal setup",
            )?;
            let dist_cap = start_cols.max(nbands).max(32).min(space.n_mixed());
            let dist_ham = DistributedMixedBasisHamiltonian::new(
                comm,
                &basis_pw,
                &grid_pw,
                &nl_pw,
                &basis_aug,
                &grid_aug,
                &nl_aug,
                pw_density_basis,
                space,
                mb_cfg.dense_solver_max_dim,
                dist_cap,
                threads,
                pool.clone(),
            )
            .map_err(mb_err)?;
            ActiveMbHam::Distributed {
                ham: Box::new(dist_ham),
                nl_aug,
                aug_range,
            }
        } else {
            let nl_aug = NonlocalOperator::new(&basis_aug, volume, &species)?;
            let nl_pw = NonlocalOperator::new(&basis_pw, volume, &species)?;
            let ham_aug = Hamiltonian::new_with_grid(
                &basis_aug,
                grid_aug.clone(),
                Array3::zeros(dims),
                nl_aug,
            )?
            .with_band_pool(threads, pool.clone())?;
            let ham_pw =
                Hamiltonian::new_with_grid(&basis_pw, grid_pw, Array3::zeros(pw_dims), nl_pw)?
                    .with_band_pool(threads, pool.clone())?;
            let mb_ham = MixedBasisHamiltonian::new_block_decomposed(
                ham_aug,
                ham_pw,
                pw_density_basis,
                space,
                mb_cfg.dense_solver_max_dim,
            )
            .map_err(mb_err)?;
            ActiveMbHam::Serial(Box::new(mb_ham))
        };

        bases_pw.push(basis_pw);
        bases_aug.push(basis_aug);
        grids_aug.push(grid_aug);
        mb_hams.push(active_ham);
        start_bases.push(start_basis);
    }
    let _ = &bases_pw;

    let mut mb_hub = options
        .hubbard
        .as_deref()
        .map(|m| {
            MixedBasisHubbard::new(
                m,
                cell,
                atoms,
                potentials,
                &bases_aug,
                &mut mb_hams,
                comm,
                options.radial_even_rule,
            )
        })
        .transpose()?;

    let mb_report = MixedBasisReport::from_k_reports(
        &k_reports,
        options.cutoff_hartree,
        mb_cfg.ecut_aug_ha,
        mb_cfg.enrichment.label(),
    );
    let setup_time = total_start.elapsed();

    // Build reference Coulomb-metric Broyden mixer (with Thomas-Fermi/Kerker preconditioning
    // when requested), keeping LinearMixer for explicit linear mixing and PulayMixer fallback
    // only if DensityPlan rejects a non-standard overridden grid.
    struct RefBroydenState {
        plan: DensityPlan,
        n_density_g: usize,
        metric: Metric,
        broyden: Broyden,
        in_planes: Vec<f64>,
        out_planes: Vec<f64>,
        x_g: Vec<Complex64>,
        y_g: Vec<Complex64>,
        f_g: Vec<Complex64>,
        next_g: Vec<Complex64>,
        next_planes: Vec<f64>,
        x_g_cached: bool,
        last_diag: BroydenDiagnostics,
        last_cond: ConditioningDiagnostics,
    }
    enum ActiveMixer {
        Broyden(Box<RefBroydenState>),
        Pulay(Box<PulayMixer>),
        Linear(LinearMixer),
    }

    let hub_joint_params = mb_hub
        .as_ref()
        .map_or(0, MixedBasisHubbard::mixed_parameters);
    let mut mixer = match options.mixing {
        crate::model::Mixing::Linear { beta } => ActiveMixer::Linear(LinearMixer { beta }),
        crate::model::Mixing::Pulay { beta, history }
        | crate::model::Mixing::KerkerPulay { beta, history, .. } => {
            let preconditioning = match options.mixing {
                crate::model::Mixing::KerkerPulay { .. } => Preconditioning::ThomasFermi,
                _ => request.profile.preconditioning,
            };
            let mix_profile = Profile {
                beta: request.profile.beta.min(beta).clamp(0.05, 1.0),
                history: request.profile.history.max(history).clamp(1, 25),
                threshold_ry: request.profile.threshold_ry,
                preconditioning,
            };
            let try_broyden = (|| -> Result<RefBroydenState, ScfError> {
                let plan = DensityPlan::with_fft(
                    comm,
                    cell,
                    options.strain_reference.as_deref(),
                    dims,
                    4.0 * mb_cfg.ecut_aug_ha,
                    4.0 * mb_cfg.ecut_aug_ha,
                    dist_fields.as_ref().and_then(|d| d.fields.shared_fft()),
                )?;
                let ng = plan.g2.len();
                let nplanes = plan.plane_len();
                let mut metric = Metric::new(
                    volume,
                    &plan.g2,
                    &plan.smooth,
                    comm.size(),
                    25 * 26 / 2 + 25,
                )?;
                let mut broyden =
                    Broyden::new(mix_profile, &plan.g2, &plan.smooth, volume, electrons)?;
                if let Some(hub) = mb_hub.as_ref()
                    && hub_joint_params > 0
                {
                    metric.append_hubbard_block(&hub.weights)?;
                    broyden.append_hubbard_block(hub_joint_params)?;
                }
                broyden.condition_history();
                let total_len = ng + hub_joint_params;
                Ok(RefBroydenState {
                    plan,
                    n_density_g: ng,
                    metric,
                    broyden,
                    in_planes: vec![0.0; nplanes],
                    out_planes: vec![0.0; nplanes],
                    x_g: vec![Complex64::default(); total_len],
                    y_g: vec![Complex64::default(); total_len],
                    f_g: vec![Complex64::default(); total_len],
                    next_g: vec![Complex64::default(); total_len],
                    next_planes: vec![0.0; nplanes],
                    x_g_cached: false,
                    last_diag: BroydenDiagnostics::default(),
                    last_cond: ConditioningDiagnostics::default(),
                })
            })();
            match try_broyden {
                Ok(state) => ActiveMixer::Broyden(Box::new(state)),
                Err(_) => {
                    let b = beta.min(request.profile.beta.max(0.2));
                    let h = history.max(request.profile.history);
                    ActiveMixer::Pulay(Box::new(
                        PulayMixer::new(b, h).map_err(|e| ScfError::Numerical(e.to_string()))?,
                    ))
                }
            }
        }
    };
    let linear_beta = match options.mixing {
        crate::model::Mixing::Linear { beta }
        | crate::model::Mixing::Pulay { beta, .. }
        | crate::model::Mixing::KerkerPulay { beta, .. } => beta.min(0.4),
    };
    let xc_screens_negative =
        dft_numerics::switches::on(dft_numerics::switches::Id::XC_SCREEN_NEGATIVE);

    // Convergence tolerances.
    let std_thresh = options.standard.map(|p| p.threshold_ha);
    let standard_fp_mode = std_thresh.is_some() && options.verification == Verification::FixedPoint;
    let profile_thresh_ha = 0.5 * request.profile.threshold_ry;
    let raw_energy_tol = options
        .energy_tolerance
        .min(std_thresh.unwrap_or(options.energy_tolerance))
        .min(profile_thresh_ha);
    let coulomb_tol = raw_energy_tol.max(1e-24);
    let energy_tol = raw_energy_tol.max(1e-13);
    let audit_tol = energy_tol.min(1e-9);
    let density_tol = options
        .density_tolerance
        .min((raw_energy_tol * 100.0).min(1e-8))
        .max(1e-12);
    let final_eig_tol = options
        .eigen_tolerance
        .min((raw_energy_tol * 10.0).min(1e-9))
        .max(1e-12);

    let mut xc_scratch = Array3::zeros(dims);
    let mut warm: Vec<Option<ComplexMatrix>> = vec![None; points.len()];
    let mut history: Vec<IterationRecord> = Vec::new();
    let mut electronic_history: Vec<electronic::Iteration> = Vec::new();
    let mut verification_attempts: Vec<VerificationAttempt> = Vec::new();
    let mut verification_calls: Vec<(usize, usize, SolveRecord)> = Vec::new();
    let mut hub_history: Vec<f64> = Vec::new();
    let mut hub_verification: Option<VerificationChecks> = None;
    let mut prev_energy: Option<f64> = None;
    let mut prev_density_l2 = 1.0_f64;
    let mut mixing_resets = 0usize;
    let mut converged = false;
    let mut verified_in_loop = false;
    let mut final_eval: Option<MapEval> = None;

    let mean_density = electrons / volume;
    let mut ethr_ry = if used_atomic_start {
        1e-2_f64
    } else {
        1e-4_f64
    };

    let mut completed = 0usize;
    let max_iters = options.max_iterations.max(1);
    macro_rules! checkpoint_state {
        () => {
            |visit: crate::refscf::stepper::Visit<'_, '_>| -> Result<usize, ScfError> {
                let io = match visit {
                    crate::refscf::stepper::Visit::Checkpoint(io) => io,
                    crate::refscf::stepper::Visit::Policy(_) => {
                        return Err(ScfError::InvalidInput(
                            "mixed_basis: live policy control is not supported yet",
                        ));
                    }
                };
                if options.hubbard.is_some() {
                    return Err(ScfError::InvalidInput(
                        "mixed_basis + hubbard does not support checkpoint save/resume (DFTU-1)",
                    ));
                }
                crate::refscf::checkpoint::header(
                    io,
                    &input,
                    request.profile,
                    comm,
                    "mixed-basis",
                    dims,
                )?;
                io.same(&mb_cfg.ecut_aug_ha)?;
                io.same(&mb_cfg.overlap_threshold)?;
                io.same(&mb_cfg.dense_solver_max_dim)?;
                io.same(&mb_cfg.enrichment.label().to_owned())?;
                io.same(&policy.is_some())?;
                io.same(&request.symmetry.is_some())?;
                let sym_ops = request.symmetry.as_ref().map_or(0usize, |s| {
                    s.operations(options.crystal_density_group).len()
                });
                io.same(&sym_ops)?;
                io.same(&options.crystal_density_group)?;
                io.same(&points.len())?;
                for p in &points {
                    io.same(&p.fractional)?;
                    io.same(&p.weight)?;
                }
                io.value(&mut completed)?;
                io.value(&mut nbands)?;
                if nbands == 0 || mb_hams.iter().any(|h| nbands > h.space().n_mixed()) {
                    return Err(crate::refscf::checkpoint::invalid(
                        "mixed_basis nbands out of range",
                    ));
                }
                let mut n_flat: Vec<f64> = n_in.iter().copied().collect();
                io.planes(&mut n_flat)?;
                if io.loading() {
                    n_in = Array3::from_shape_vec(dims, n_flat).map_err(|_| {
                        crate::refscf::checkpoint::invalid("mixed_basis density shape")
                    })?;
                }
                match &mut mixer {
                    ActiveMixer::Broyden(st) => {
                        io.same(&0u64)?;
                        io.same(&st.plan.g2)?;
                        st.broyden.checkpoint(io, &st.metric)?;
                        io.value(&mut st.x_g_cached)?;
                        if st.x_g_cached {
                            io.reciprocal(&mut st.x_g)?;
                        }
                        io.value(&mut st.last_diag)?;
                        io.value(&mut st.last_cond)?;
                    }
                    ActiveMixer::Linear(_) => {
                        io.same(&1u64)?;
                    }
                    ActiveMixer::Pulay(_) => {
                        return Err(crate::refscf::checkpoint::invalid(
                            "mixed_basis fallback Pulay mixer checkpoint is unsupported",
                        ));
                    }
                }
                for (ik, slot) in warm.iter_mut().enumerate() {
                    let mut present = slot.is_some();
                    io.value(&mut present)?;
                    if present {
                        let expected_rows = match &mb_hams[ik] {
                            ActiveMbHam::Serial(h) => h.space().n_mixed(),
                            ActiveMbHam::Distributed { ham, .. } => ham.local_rows().len(),
                        };
                        let mut mat = if io.loading() {
                            ComplexMatrix::zeros(expected_rows, nbands)
                                .map_err(|e| ScfError::Numerical(e.to_string()))?
                        } else {
                            slot.clone().unwrap()
                        };
                        io.complex(&mut mat)?;
                        if mat.rows() != expected_rows || mat.cols() != nbands {
                            return Err(crate::refscf::checkpoint::invalid(
                                "mixed_basis warm eigenvector shape mismatch",
                            ));
                        }
                        if io.loading() {
                            *slot = Some(mat);
                        }
                    } else if io.loading() {
                        *slot = None;
                    }
                }
                io.value(&mut ethr_ry)?;
                io.value(&mut prev_energy)?;
                io.value(&mut prev_density_l2)?;
                io.value(&mut mixing_resets)?;
                io.value(&mut history)?;
                io.value(&mut electronic_history)?;
                io.value(&mut verification_attempts)?;
                io.value(&mut verification_calls)?;
                crate::refscf::checkpoint::counters(
                    completed,
                    max_iters,
                    history.len(),
                    ethr_ry,
                    prev_density_l2,
                )?;
                if policy.is_some() && electronic_history.len() != completed {
                    return Err(crate::refscf::checkpoint::invalid(
                        "mixed_basis electronic history length",
                    ));
                }
                if verification_attempts
                    .iter()
                    .any(|a| a.passed || a.iteration > completed)
                {
                    return Err(crate::refscf::checkpoint::invalid(
                        "mixed_basis verification history",
                    ));
                }
                Ok(completed)
            }
        };
    }

    boundary.ready_state(checkpoint_state!()).await;

    for iter in completed + 1..=max_iters {
        let eig_tol = (0.5 * ethr_ry).max(5e-14);
        let occupied = match &fixed_occ {
            Some(occ) => occ.iter().filter(|&&f| f > 0.0).count().min(nbands),
            None => ((electrons / 2.0).ceil() as usize + 1).min(nbands),
        };
        let ultra_tight_std = std_thresh.is_some_and(|t| t <= 1e-10);
        let need_step_full_audit = !standard_fp_mode || iter == options.max_iterations;
        let strict_res_tol = if !standard_fp_mode {
            Some((prev_density_l2 * 1e-2).clamp((0.05 * final_eig_tol).min(1e-11), 1e-5))
        } else if ultra_tight_std && prev_density_l2 < 1e-3 {
            // Near tight fixed-point convergence (e.g. 5e-11 Ha stress/force runs), polish
            // occupied residual norms so Broyden sees noise-free densities without slowing
            // down early SCF iterations.
            Some((prev_density_l2 * 1e-2).clamp((0.05 * final_eig_tol).min(1e-11), 1e-6))
        } else {
            None
        };

        let mut eval = evaluate_ks_map(
            comm,
            cell,
            options,
            &points,
            &bases_aug,
            &grids_aug,
            &mut mb_hams,
            &start_bases,
            serial_fields.as_ref(),
            ewald_energy.energy.0,
            &n_in,
            nbands,
            occupied,
            iter == 1,
            electrons,
            fixed_occ.as_deref(),
            fd_theta,
            eig_tol,
            strict_res_tol,
            need_step_full_audit,
            &warm,
            &pool,
            threads,
            &mut fft,
            &mut xc_scratch,
            dist_fields.as_mut(),
            mb_sym.as_mut(),
            iter,
            false,
            mb_hub.as_mut(),
        )?;

        // Automatic Fermi-Dirac band growth if highest retained band carries non-negligible occupation.
        if fd_theta.is_some() && nbands < fd_band_cap {
            let max_edge_frac = eval
                .occupations_per_k
                .iter()
                .map(|occ| occ.last().copied().unwrap_or(0.0) / 2.0)
                .fold(0.0_f64, f64::max);
            if max_edge_frac > 1e-6 {
                let next_nb = electronic::BandGrowth::next(nbands, fd_band_cap);
                if next_nb > nbands && mb_hams.iter().all(|h| next_nb <= h.space().n_mixed()) {
                    nbands = next_nb;
                    warm.fill(None);
                    let new_occ = ((electrons / 2.0).ceil() as usize + 1).min(nbands);
                    eval = evaluate_ks_map(
                        comm,
                        cell,
                        options,
                        &points,
                        &bases_aug,
                        &grids_aug,
                        &mut mb_hams,
                        &start_bases,
                        serial_fields.as_ref(),
                        ewald_energy.energy.0,
                        &n_in,
                        nbands,
                        new_occ,
                        true,
                        electrons,
                        fixed_occ.as_deref(),
                        fd_theta,
                        eig_tol,
                        strict_res_tol,
                        need_step_full_audit,
                        &warm,
                        &pool,
                        threads,
                        &mut fft,
                        &mut xc_scratch,
                        dist_fields.as_mut(),
                        mb_sym.as_mut(),
                        iter,
                        false,
                        mb_hub.as_mut(),
                    )?;
                }
            }
        }

        for (slot, pack) in warm.iter_mut().zip(&eval.packs) {
            *slot = Some(pack.u_local.as_ref().unwrap_or(&pack.u_mixed).clone());
        }

        let density_l2 = (dv
            * eval
                .n_out
                .iter()
                .zip(&n_in)
                .map(|(&o, &i)| (o - i) * (o - i))
                .sum::<f64>())
        .sqrt();

        if let Some(h_out) = eval.hub_out.as_ref() {
            hub_history.push(RefHubbard::max_frobenius(&h_out.n_out, &h_out.n_in)?);
        }

        // Compute Coulomb error dr2 = E_H[n_out - n_in] (+ Hubbard metric term when active)
        // reusing DensityPlan FFT (and cached x_g from previous Broyden step).
        let mut coulomb_err = match &mut mixer {
            ActiveMixer::Broyden(st) => {
                let nd = st.n_density_g;
                if !st.x_g_cached {
                    st.plan.planes_from_full(&n_in, &mut st.in_planes)?;
                    st.plan.forward(comm, &st.in_planes, &mut st.x_g[..nd])?;
                }
                st.plan.planes_from_full(&eval.n_out, &mut st.out_planes)?;
                st.plan.forward(comm, &st.out_planes, &mut st.y_g[..nd])?;
                if hub_joint_params > 0
                    && let (Some(hub), Some(h_out)) = (mb_hub.as_ref(), eval.hub_out.as_ref())
                {
                    hub.n_in
                        .pack(&mut st.x_g[nd..])
                        .map_err(|e| ScfError::Numerical(e.to_string()))?;
                    h_out
                        .n_out
                        .pack(&mut st.y_g[nd..])
                        .map_err(|e| ScfError::Numerical(e.to_string()))?;
                }
                for ((f, &y), &x) in st.f_g.iter_mut().zip(&st.y_g).zip(&st.x_g) {
                    *f = y - x;
                }
                0.5 * st.metric.norm(comm, &st.f_g)?
            }
            _ => {
                if let Some(df) = dist_fields.as_mut() {
                    df.hartree_difference_energy(comm, &eval.n_out, &n_in, volume)?
                } else {
                    hartree_difference_energy(
                        &eval.n_out,
                        &n_in,
                        &density_basis_aug,
                        &density_grid_aug,
                        volume,
                        &mut fft,
                    )?
                }
            }
        };
        if let (Some(hub), Some(h_out)) = (mb_hub.as_ref(), eval.hub_out.as_ref())
            && hub.active
            && (hub_joint_params == 0 || !matches!(mixer, ActiveMixer::Broyden(_)))
        {
            coulomb_err += 0.5 * hub.residual_norm(&h_out.n_out, &h_out.n_in)?;
        }
        let dr2_ry = 2.0 * coulomb_err;

        let var_energy = match &eval.fd_eval {
            Some(fd) => eval.audit.total_hartree() - fd.entropy_term_ha,
            None => eval.audit.total_hartree(),
        };
        let energy_change = prev_energy.map(|pe| (var_energy - pe).abs());
        let d_band = (eval.audit.total_hartree() - eval.audit.band_form).abs();
        let d_hf = (eval.audit.total_hartree() - eval.audit.harris_foulkes).abs();

        let dav_iters_per_k: Vec<usize> = eval.packs.iter().map(|p| p.iters).collect();
        let dav_total: usize = dav_iters_per_k.iter().sum();
        let h_cols_per_k: Vec<usize> = eval.packs.iter().map(|p| p.h_columns).collect();
        let h_cols_total: usize = h_cols_per_k.iter().sum();
        let charge_out = eval.n_out.sum() * dv;
        let charge_in = n_in.sum() * dv;
        let min_density = eval.n_out.iter().copied().fold(f64::INFINITY, f64::min);

        let criteria_met = if standard_fp_mode && !ultra_tight_std {
            iter >= 2 && coulomb_err <= coulomb_tol
        } else if standard_fp_mode {
            // Ultra-tight fixed-point mode (<= 1e-10 Ha, e.g. stress/force runs): also wait for
            // density L2 convergence so forces reach sub-1e-10 Ha/Bohr parity, then let
            // verification enforce `ver_coulomb < threshold_ha` and full-audit HF/band-form
            // consistency without stalling on large-system |local| ~ 1e3 Ha IEEE-754 floor.
            iter >= 2 && coulomb_err <= coulomb_tol && density_l2 <= density_tol
        } else {
            (iter >= 2 || density_l2 <= 1e-12)
                && density_l2 <= density_tol
                && coulomb_err <= coulomb_tol
                && energy_change.is_none_or(|de| de <= energy_tol)
                && d_band <= audit_tol
                && d_hf <= audit_tol
                && eval.audit.functional_difference_bound <= audit_tol.max(1e-9)
                && eval.max_eig_res <= final_eig_tol
        };

        let mut stop_now = false;
        let mut verified_eval: Option<MapEval> = None;

        if criteria_met && standard_fp_mode {
            let threshold_ha = std_thresh.expect("standard threshold");
            let verify_ethr_ha =
                (0.5 * next_ethr_ry(ethr_ry, dr2_ry, electrons)).clamp(5e-14, 1e-12);
            // For tight thresholds (e.g. FD force tests at 1e-10..1e-14 Ha), polish
            // occupied residual norms so analytic Pulay forces stay exact.
            let verify_res_tol = if threshold_ha <= 1e-10 {
                Some((0.05 * final_eig_tol).clamp(1e-12, 1e-11))
            } else if threshold_ha <= 1e-9 {
                Some(1e-9)
            } else {
                Some(1e-6)
            };
            let ver_occupied = match &fixed_occ {
                Some(occ) => occ.iter().filter(|&&f| f > 0.0).count().min(nbands),
                None => eval
                    .occupations_per_k
                    .iter()
                    .map(|occ| {
                        occ.iter()
                            .rposition(|&f| f > 1e-10)
                            .map_or(1, |idx| idx + 1)
                    })
                    .max()
                    .unwrap_or(1)
                    .min(nbands),
            };
            let hub_saved = match (&mut mb_hub, eval.hub_out.as_ref()) {
                (Some(hub), Some(h_out)) if hub.active => {
                    let prev = hub.n_in.clone();
                    hub.n_in = h_out.n_out.clone();
                    Some(prev)
                }
                _ => None,
            };
            let t_ver = Instant::now();
            let ver_eval = evaluate_ks_map(
                comm,
                cell,
                options,
                &points,
                &bases_aug,
                &grids_aug,
                &mut mb_hams,
                &start_bases,
                serial_fields.as_ref(),
                ewald_energy.energy.0,
                &eval.n_out,
                nbands,
                ver_occupied,
                false,
                electrons,
                fixed_occ.as_deref(),
                fd_theta,
                verify_ethr_ha,
                verify_res_tol,
                true,
                &warm,
                &pool,
                threads,
                &mut fft,
                &mut xc_scratch,
                dist_fields.as_mut(),
                mb_sym.as_mut(),
                iter,
                true,
                mb_hub.as_mut(),
            )?;
            let ver_wall = t_ver.elapsed();
            let ver_hub_checks = match (
                mb_hub.as_ref(),
                eval.hub_out.as_ref(),
                ver_eval.hub_out.as_ref(),
            ) {
                (Some(hub), Some(a), Some(b)) => {
                    Some(hub.verification_checks(&a.n_out, &b.n_out, threshold_ha)?)
                }
                _ => None,
            };
            let hub_passed = match (mb_hub.as_ref(), ver_hub_checks.as_ref()) {
                (Some(hub), Some(c)) if hub.active => c.passed(),
                _ => true,
            };
            let ver_coulomb = if let Some(df) = dist_fields.as_mut() {
                df.hartree_difference_energy(comm, &ver_eval.n_out, &eval.n_out, volume)?
            } else {
                hartree_difference_energy(
                    &ver_eval.n_out,
                    &eval.n_out,
                    &density_basis_aug,
                    &density_grid_aug,
                    volume,
                    &mut fft,
                )?
            };
            let ver_density_res = (dv
                * ver_eval
                    .n_out
                    .iter()
                    .zip(&eval.n_out)
                    .map(|(&a, &b)| (a - b) * (a - b))
                    .sum::<f64>())
            .sqrt();
            let mut max_eig_delta = 0.0_f64;
            for ik in 0..points.len() {
                for b in 0..nbands {
                    if eval.occupations_per_k[ik][b] > 1e-10 {
                        max_eig_delta = max_eig_delta
                            .max((ver_eval.packs[ik].evals[b] - eval.packs[ik].evals[b]).abs());
                    }
                }
            }
            let ver_dav: usize = ver_eval.packs.iter().map(|p| p.iters).sum();
            let ver_h_cols: usize = ver_eval.packs.iter().map(|p| p.h_columns).sum();
            let ver_d_hf = (ver_eval.audit.total_hartree() - ver_eval.audit.harris_foulkes).abs();
            let ver_d_band = (ver_eval.audit.total_hartree() - ver_eval.audit.band_form).abs();
            let hf_gate = (10.0 * threshold_ha).max(1e-9);
            let passed = ver_coulomb.is_finite()
                && ver_coulomb < threshold_ha
                && ver_d_hf.is_finite()
                && ver_d_hf <= hf_gate
                && ver_d_band.is_finite()
                && ver_d_band <= hf_gate
                && hub_passed;

            if policy.is_some() {
                verification_calls.extend(ver_eval.packs.iter().enumerate().map(|(ik, pack)| {
                    (
                        0usize,
                        ik,
                        build_solve_record(verify_ethr_ha, false, nbands, pack),
                    )
                }));
            }
            verification_attempts.push(VerificationAttempt {
                iteration: iter,
                passed,
                coulomb_error_ha: ver_coulomb,
                threshold_ha,
                eigen_tolerance_ha: verify_ethr_ha,
                residual_bound_ha: None,
                density_residual: ver_density_res,
                occupied_eigenvalue_change_ha: max_eig_delta,
                strict_criteria_met: ver_density_res <= options.density_tolerance
                    && ver_eval.max_eig_res <= options.eigen_tolerance,
                davidson_iterations: ver_dav,
                operator_applications: ver_h_cols,
                wall: ver_wall,
                spin_density_residual: None,
                occupation_change_electrons: None,
                chemical_potential_change_ha: None,
                moment_change: None,
            });
            for (slot, pack) in warm.iter_mut().zip(&ver_eval.packs) {
                *slot = Some(pack.u_local.as_ref().unwrap_or(&pack.u_mixed).clone());
            }
            if passed {
                stop_now = true;
                verified_in_loop = true;
                hub_verification = ver_hub_checks;
                verified_eval = Some(ver_eval);
            } else {
                if let (Some(hub), Some(prev)) = (mb_hub.as_mut(), hub_saved) {
                    hub.n_in = prev;
                }
                ethr_ry = (0.1 * ethr_ry).max(1e-13);
            }
        } else if criteria_met {
            stop_now = true;
        }

        let mut mix_time = Duration::ZERO;
        let mut mixer_reset = false;
        let mut mixing_fraction = 1.0_f64;

        if !stop_now && iter < options.max_iterations {
            let t_mix = Instant::now();
            let in_slice = n_in
                .as_slice()
                .ok_or(ScfError::InvalidInput("mixed_basis: noncontiguous density"))?;
            let out_slice = eval
                .n_out
                .as_slice()
                .ok_or(ScfError::InvalidInput("mixed_basis: noncontiguous density"))?;

            match &mut mixer {
                ActiveMixer::Broyden(st) => {
                    match st
                        .broyden
                        .update(comm, &mut st.metric, &st.x_g, &st.f_g, &mut st.next_g)
                    {
                        Ok(diag) => {
                            let nd = st.n_density_g;
                            st.last_diag = diag;
                            st.last_cond = st.broyden.conditioning_diagnostics();
                            st.plan
                                .inverse(comm, &st.next_g[..nd], &mut st.next_planes)?;
                            let min_prop =
                                st.next_planes.iter().copied().fold(f64::INFINITY, f64::min);
                            let local_bad_neg = if xc_screens_negative {
                                min_prop < -0.05
                            } else {
                                min_prop < -1e-14
                            };
                            let bad_neg = if use_distributed {
                                let mut all = [0.0_f64];
                                comm.tree_sum_f64(&[f64::from(local_bad_neg)], &mut all)
                                    .map_err(|e| {
                                        ScfError::Numerical(format!("mixed_basis mix agree: {e}"))
                                    })?;
                                all[0] != 0.0
                            } else {
                                local_bad_neg
                            };
                            if bad_neg {
                                st.x_g_cached = false;
                                mixing_fraction = linear_beta;
                                let next_vec: Vec<f64> = in_slice
                                    .iter()
                                    .zip(out_slice)
                                    .map(|(&a, &b)| a + linear_beta * (b - a))
                                    .collect();
                                n_in = Array3::from_shape_vec(dims, next_vec)
                                    .map_err(|e| ScfError::Numerical(e.to_string()))?;
                                if let (Some(hub), Some(h_out)) =
                                    (mb_hub.as_mut(), eval.hub_out.as_ref())
                                    && hub.active
                                {
                                    hub.advance(None, &h_out.n_out, linear_beta)?;
                                }
                            } else {
                                if let Some(df) = dist_fields.as_ref() {
                                    n_in = df.fields.gather(comm, &st.next_planes)?;
                                } else {
                                    st.plan.write_serial_full(&st.next_planes, &mut n_in)?;
                                }
                                st.x_g[..nd].copy_from_slice(&st.next_g[..nd]);
                                st.x_g_cached = true;
                                if let (Some(hub), Some(h_out)) =
                                    (mb_hub.as_mut(), eval.hub_out.as_ref())
                                    && hub.active
                                {
                                    let tail = (hub_joint_params > 0).then_some(&st.next_g[nd..]);
                                    hub.advance(tail, &h_out.n_out, 1.0)?;
                                }
                            }
                        }
                        Err(_) => {
                            st.x_g_cached = false;
                            mixer_reset = true;
                            mixing_resets += 1;
                            mixing_fraction = linear_beta;
                            let next_vec: Vec<f64> = in_slice
                                .iter()
                                .zip(out_slice)
                                .map(|(&a, &b)| a + linear_beta * (b - a))
                                .collect();
                            n_in = Array3::from_shape_vec(dims, next_vec)
                                .map_err(|e| ScfError::Numerical(e.to_string()))?;
                            if let (Some(hub), Some(h_out)) =
                                (mb_hub.as_mut(), eval.hub_out.as_ref())
                                && hub.active
                            {
                                hub.advance(None, &h_out.n_out, linear_beta)?;
                            }
                        }
                    }
                }
                ActiveMixer::Pulay(pm) => {
                    let mut next_vec = match pm.mix(in_slice, out_slice, mean_density) {
                        Ok(v) => v,
                        Err(_) => {
                            pm.reset();
                            mixer_reset = true;
                            mixing_resets += 1;
                            in_slice
                                .iter()
                                .zip(out_slice)
                                .map(|(&a, &b)| a + linear_beta * (b - a))
                                .collect()
                        }
                    };
                    let min_prop = next_vec.iter().copied().fold(f64::INFINITY, f64::min);
                    if (!xc_screens_negative && min_prop < -1e-14) || min_prop < -0.05 {
                        pm.reset();
                        mixer_reset = true;
                        mixing_resets += 1;
                        mixing_fraction = linear_beta;
                        next_vec = in_slice
                            .iter()
                            .zip(out_slice)
                            .map(|(&a, &b)| a + linear_beta * (b - a))
                            .collect();
                    }
                    n_in = Array3::from_shape_vec(dims, next_vec)
                        .map_err(|e| ScfError::Numerical(e.to_string()))?;
                    if let (Some(hub), Some(h_out)) = (mb_hub.as_mut(), eval.hub_out.as_ref())
                        && hub.active
                    {
                        hub.advance(None, &h_out.n_out, linear_beta)?;
                    }
                }
                ActiveMixer::Linear(lm) => {
                    let next_vec = lm
                        .mix(in_slice, out_slice, mean_density)
                        .map_err(|e| ScfError::Numerical(e.to_string()))?;
                    n_in = Array3::from_shape_vec(dims, next_vec)
                        .map_err(|e| ScfError::Numerical(e.to_string()))?;
                    if let (Some(hub), Some(h_out)) = (mb_hub.as_mut(), eval.hub_out.as_ref())
                        && hub.active
                    {
                        hub.advance(None, &h_out.n_out, lm.beta)?;
                    }
                }
            }
            mix_time = t_mix.elapsed();
        }

        eval.timings.mixing = mix_time;
        let (mixing_diag, history_cond, mix_hist_used, pulay_last) = match &mixer {
            ActiveMixer::Broyden(st) => (
                st.last_diag,
                st.last_cond,
                Some(st.last_diag.occupancy),
                None,
            ),
            ActiveMixer::Pulay(pm) => {
                let pulay_step = pm.last_step();
                (
                    BroydenDiagnostics {
                        iteration: iter,
                        occupancy: pm.history_len(),
                        inserted_slot: None,
                        gamma_l2: pulay_step.map_or(0.0, |p| p.step_norm),
                        gamma_max: pulay_step.map_or(0.0, |p| p.residual_norm),
                        condition: pulay_step
                            .map(|p| p.gram_condition)
                            .filter(|c| c.is_finite()),
                    },
                    ConditioningDiagnostics::default(),
                    Some(pm.history_len()),
                    pulay_step.cloned(),
                )
            }
            ActiveMixer::Linear(_) => (
                BroydenDiagnostics::default(),
                ConditioningDiagnostics::default(),
                None,
                None,
            ),
        };

        if policy.is_some() {
            let entropy_ha = eval.fd_eval.map_or(0.0, |fd| fd.entropy_term_ha);
            let el_count = eval.fd_eval.map_or(charge_out, |fd| fd.electron_count);
            let total_ha = eval.audit.total_hartree();
            let calls: Vec<(usize, usize, SolveRecord)> = eval
                .packs
                .iter()
                .enumerate()
                .map(|(ik, pack)| {
                    (
                        0usize,
                        ik,
                        build_solve_record(eig_tol, iter == 1, nbands, pack),
                    )
                })
                .collect();
            electronic_history.push(electronic::Iteration {
                iteration: iter,
                dr2_ry,
                ethr_ry: 2.0 * eig_tol,
                first_iteration_redo: false,
                energy_ha: total_ha,
                entropy_term_ha: entropy_ha,
                free_energy_ha: total_ha - entropy_ha,
                electron_count: el_count,
                grand_potential_ha: None,
                moment_mu_b: 0.0,
                residual_guard_ha: eval.max_eig_res,
                mixing: mixing_diag,
                history_conditioning: history_cond,
                mixing_fraction,
                calls,
            });
        }
        history.push(IterationRecord {
            standard_error_ha: Some(coulomb_err),
            standard_redo: false,
            iteration: iter,
            energy: eval.audit.clone(),
            energy_change,
            density_residual: density_l2,
            max_eigen_residual: eval.max_eig_res,
            requested_eigen_tolerance: eig_tol,
            davidson_iterations: dav_total,
            operator_applications: h_cols_total,
            davidson_iterations_per_k: dav_iters_per_k.clone(),
            operator_applications_per_k: h_cols_per_k,
            charge_error: (charge_out - electrons).abs(),
            input_charge_error: (charge_in - electrons).abs(),
            min_density,
            mixing_fraction,
            mixer_reset,
            density_contraction: (iter > 1 && prev_density_l2 > 0.0)
                .then_some(density_l2 / prev_density_l2),
            mixing_history_used: mix_hist_used,
            mixing_resets,
            mixing_raw_recovery: false,
            fixed_point_certificate: None,
            timings: eval.timings.clone(),
            pulay: pulay_last,
        });

        prev_energy = Some(var_energy);
        prev_density_l2 = density_l2;
        ethr_ry = next_ethr_ry(ethr_ry, dr2_ry, electrons);
        completed = iter;

        let mut step_report = crate::refscf::stepper::StepReport::new(
            iter,
            crate::refscf::stepper::StepKind::Ordinary,
            dr2_ry,
            var_energy,
            ethr_ry,
            h_cols_total,
        );
        step_report.safe_point = true;

        if stop_now {
            boundary.publish(step_report);
            converged = true;
            final_eval = Some(verified_eval.unwrap_or(eval));
            break;
        }
        if iter == max_iters {
            boundary.publish(step_report);
            final_eval = Some(eval);
            break;
        }
        boundary.emit_state(step_report, checkpoint_state!()).await;
    }

    let mut delivered = final_eval.expect("at least one SCF iteration ran");

    // Fixed-point verification report (standard mode) or strict certificate evaluation.
    let mut verification: Option<VerificationReport> = if !verification_attempts.is_empty() {
        Some(VerificationReport {
            attempts: verification_attempts,
            schedule: None,
        })
    } else {
        None
    };

    if converged && !verified_in_loop {
        let verify_tol = (0.05 * final_eig_tol).min(1e-12);
        let ver_occupied = match &fixed_occ {
            Some(occ) => occ.iter().filter(|&&f| f > 0.0).count().min(nbands),
            None => nbands,
        };
        if let (Some(hub), Some(h_out)) = (mb_hub.as_mut(), delivered.hub_out.as_ref())
            && hub.active
        {
            hub.n_in = h_out.n_out.clone();
        }
        let t_ver = Instant::now();
        let ver_eval = evaluate_ks_map(
            comm,
            cell,
            options,
            &points,
            &bases_aug,
            &grids_aug,
            &mut mb_hams,
            &start_bases,
            serial_fields.as_ref(),
            ewald_energy.energy.0,
            &delivered.n_out,
            nbands,
            ver_occupied,
            false,
            electrons,
            fixed_occ.as_deref(),
            fd_theta,
            verify_tol,
            Some(verify_tol),
            true,
            &warm,
            &pool,
            threads,
            &mut fft,
            &mut xc_scratch,
            dist_fields.as_mut(),
            mb_sym.as_mut(),
            history.len(),
            true,
            mb_hub.as_mut(),
        )?;
        let ver_wall = t_ver.elapsed();
        let ver_hub_checks = match (
            mb_hub.as_ref(),
            delivered.hub_out.as_ref(),
            ver_eval.hub_out.as_ref(),
        ) {
            (Some(hub), Some(a), Some(b)) => Some(
                hub.verification_checks(
                    &a.n_out,
                    &b.n_out,
                    options
                        .standard
                        .map_or(profile_thresh_ha, |p| p.threshold_ha),
                )?,
            ),
            _ => None,
        };
        if ver_hub_checks.is_some() {
            hub_verification = ver_hub_checks.clone();
        }
        let ver_coulomb = if let Some(df) = dist_fields.as_mut() {
            df.hartree_difference_energy(comm, &ver_eval.n_out, &delivered.n_out, volume)?
        } else {
            hartree_difference_energy(
                &ver_eval.n_out,
                &delivered.n_out,
                &density_basis_aug,
                &density_grid_aug,
                volume,
                &mut fft,
            )?
        };
        let ver_density_res = (dv
            * ver_eval
                .n_out
                .iter()
                .zip(&delivered.n_out)
                .map(|(&a, &b)| (a - b) * (a - b))
                .sum::<f64>())
        .sqrt();
        let mut max_eig_delta = 0.0_f64;
        for ik in 0..points.len() {
            for b in 0..nbands {
                if delivered.occupations_per_k[ik][b] > 1e-10 {
                    max_eig_delta = max_eig_delta
                        .max((ver_eval.packs[ik].evals[b] - delivered.packs[ik].evals[b]).abs());
                }
            }
        }
        let ver_dav_per_k: Vec<usize> = ver_eval.packs.iter().map(|p| p.iters).collect();
        let ver_dav: usize = ver_dav_per_k.iter().sum();
        let ver_h_cols_per_k: Vec<usize> = ver_eval.packs.iter().map(|p| p.h_columns).collect();
        let ver_h_cols: usize = ver_h_cols_per_k.iter().sum();

        if policy.is_some() {
            verification_calls = ver_eval
                .packs
                .iter()
                .enumerate()
                .map(|(ik, pack)| {
                    (
                        0usize,
                        ik,
                        build_solve_record(verify_tol, false, nbands, pack),
                    )
                })
                .collect();
        }

        delivered = ver_eval;

        if let Some(std_prof) = options.standard
            && options.verification == Verification::FixedPoint
        {
            let threshold_ha = std_prof.threshold_ha;
            let hub_passed = match (mb_hub.as_ref(), ver_hub_checks.as_ref()) {
                (Some(hub), Some(c)) if hub.active => c.passed(),
                _ => true,
            };
            let passed = ver_coulomb.is_finite() && ver_coulomb < threshold_ha && hub_passed;
            if !passed {
                converged = false;
            }
            verification = Some(VerificationReport {
                attempts: vec![VerificationAttempt {
                    iteration: history.len(),
                    passed,
                    coulomb_error_ha: ver_coulomb,
                    threshold_ha,
                    eigen_tolerance_ha: verify_tol,
                    residual_bound_ha: None,
                    density_residual: ver_density_res,
                    occupied_eigenvalue_change_ha: max_eig_delta,
                    strict_criteria_met: ver_density_res <= options.density_tolerance
                        && delivered.max_eig_res <= options.eigen_tolerance,
                    davidson_iterations: ver_dav,
                    operator_applications: ver_h_cols,
                    wall: ver_wall,
                    spin_density_residual: None,
                    occupation_change_electrons: None,
                    chemical_potential_change_ha: None,
                    moment_change: None,
                }],
                schedule: None,
            });
        } else if options.standard.is_none()
            && let Some(last) = history.last_mut()
        {
            last.fixed_point_certificate = Some(FixedPointCertificate {
                strict_residuals_per_k: delivered
                    .packs
                    .iter()
                    .map(|p| p.residuals.clone())
                    .collect(),
                buffer_residuals_per_k: vec![Vec::new(); points.len()],
                density_residual: ver_density_res,
                occupied_eigenvalue_change: max_eig_delta,
                davidson_iterations: ver_dav,
                operator_applications: ver_h_cols,
                davidson_iterations_per_k: ver_dav_per_k.clone(),
                operator_applications_per_k: ver_h_cols_per_k,
                timings: delivered.timings.clone(),
            });
        }
    }

    let delivered_psi_aug: Vec<ComplexMatrix> = (0..points.len())
        .map(|ik| lift_block_mpi(comm, mb_hams[ik].space(), &delivered.packs[ik].u_mixed))
        .collect::<Result<Vec<_>, _>>()?;

    let orbitals_mixed: Vec<ComplexMatrix> =
        delivered.packs.iter().map(|p| p.u_mixed.clone()).collect();
    let mb_result = MixedBasisResult {
        report: mb_report,
        orbitals_mixed: MixedBasisOrbitals::from_unpolarized(orbitals_mixed)?,
        used_radial_cache: radial_cache.is_some(),
    };

    let mut identity =
        ModelDescription::new(cell, atoms, potentials, options, dims, points.clone());
    if let Some(sym) = request.symmetry.as_ref() {
        identity.symmetry = sym.operations(options.crystal_density_group).to_vec();
    }
    let symmetry_report = mb_sym.map(|s| s.report);
    let start_report = StartReport {
        density: density_start_kind,
        orbitals: if used_atomic_start {
            OrbitalStartKind::Atomic
        } else {
            OrbitalStartKind::Kinetic
        },
    };

    // Assemble Run::Electronic for FermiDirac or Run::Scalar for fixed occupations.
    if let Some(pol) = policy {
        let fd_eval = delivered
            .fd_eval
            .expect("Fermi-Dirac evaluation present for FermiDirac policy");
        let mut thermo =
            ThermodynamicLedger::new(delivered.audit.total_hartree(), fd_eval.entropy_term_ha);
        thermo.chemical_potential_ha = fd_eval.roots[0].map(|r| r.mu_ha);
        thermo.electron_count = Some(fd_eval.electron_count);

        let blocks: Vec<electronic::BandBlock> = (0..points.len())
            .map(|ik| electronic::BandBlock {
                point: points[ik],
                eigenvalues_ha: delivered.packs[ik].evals.clone(),
                occupations: delivered.occupations_per_k[ik].clone(),
                residuals_ha: delivered.packs[ik].residuals.clone(),
                orbitals: delivered_psi_aug[ik].clone(),
                lazy: None,
            })
            .collect();

        let occ_id = match &pol {
            electronic::Policy::FermiDirac { theta_ha, band_cap } => OccupationIdentity::reference(
                Some((*theta_ha, Constraint::Total, *band_cap)),
                None,
                None,
                None,
            ),
            _ => unreachable!(),
        };
        let mut force_identity = identity.with_policy(occ_id);
        force_identity.reference_delivery = true;

        let hubbard_delivery = match (&mb_hub, &delivered.hub_out) {
            (Some(h), Some(o)) => Some(h.deliver(o, hub_verification, hub_history)?),
            _ => None,
        };

        let el_run = electronic::Run {
            map_diagnostics: Vec::new(),
            stalls: Vec::new(),
            start_report,
            symmetry: symmetry_report,
            converged,
            density: vec![delivered.n_out],
            blocks: vec![blocks],
            energy: delivered.audit,
            thermodynamics: thermo,
            occupations: Some(fd_eval),
            channel_electrons: vec![fd_eval.electron_count],
            moment_mu_b: 0.0,
            absolute_moment_mu_b: 0.0,
            history: electronic_history,
            verification,
            verification_calls,
            kept_hx: Vec::new(),
            band_growth: None,
            coverage_misses: Vec::new(),
            setup_s: setup_time.as_secs_f64(),
            total_s: total_start.elapsed().as_secs_f64(),
            policy: pol,
            force_identity,
            hubbard: hubbard_delivery,
            mixed_basis: Some(Box::new(mb_result)),
        };
        return Ok(Run::Electronic(Box::new(el_run)));
    }

    // Fixed insulating scalar delivery.
    let fixed_occ_vec = fixed_occ.expect("fixed occupations");
    let occupied = fixed_occ_vec.iter().filter(|&&f| f > 0.0).count();
    let k_points: Vec<KPointSolution> = (0..points.len())
        .map(|ik| KPointSolution {
            point: points[ik],
            lazy: None,
            solution: EigenSolution {
                locking: None,
                spectral_completeness: None,
                eigenvalues: delivered.packs[ik].evals.clone(),
                eigenvectors: delivered_psi_aug[ik].clone(),
                residuals: delivered.packs[ik].residuals.clone(),
                converged: vec![converged; nbands],
                buffer: fixed_occ_vec.iter().map(|&f| f == 0.0).collect(),
                residuals_certified: true,
                iterations: delivered.packs[ik].iters,
                history: Vec::new(),
                operator_applications: delivered.packs[ik].h_columns,
            },
        })
        .collect();
    let gap_hartree = (nbands > occupied && occupied > 0).then(|| {
        let vbm = k_points
            .iter()
            .map(|k| k.solution.eigenvalues[occupied - 1])
            .fold(f64::NEG_INFINITY, f64::max);
        let cbm = k_points
            .iter()
            .map(|k| k.solution.eigenvalues[occupied])
            .fold(f64::INFINITY, f64::min);
        cbm - vbm
    });

    let mut force_identity = identity.with_policy(OccupationIdentity::new(
        &vec![fixed_occ_vec.as_slice(); points.len()],
        None,
        None,
    ));
    force_identity.reference_delivery = true;

    let charge = delivered.n_out.sum() * dv;
    let scf_result = ScfResult {
        atomic_start: AtomicStartReport::default(),
        compat_mode: options.compat_mode,
        crystal_density_group: options.crystal_density_group,
        standard_stall_guard: false,
        standard_density_forcing: false,
        pw92_prefactor: options.pw92_prefactor,
        local_mesh: options.local_mesh,
        radial_even_rule: options.radial_even_rule,
        gamma_real_used: false,
        gamma_real_fallback_reason: Some("mixed_basis complex augmentation path".into()),
        force_identity,
        standard: options.standard,
        certified: converged && options.standard.is_none(),
        verification,
        spectral_completeness: None,
        energy: delivered.audit,
        energy_identity: None,
        eigenvalues: k_points[0].solution.eigenvalues.clone(),
        occupations: fixed_occ_vec,
        orbitals: k_points[0].solution.eigenvectors.clone(),
        k_points,
        gap_hartree,
        density: delivered.n_out,
        charge,
        history,
        ewald_breakdown: ewald_energy,
        setup_time,
        total_time: total_start.elapsed(),
        mixed_basis: Some(Box::new(mb_result)),
    };

    let run = driver::Run {
        map_diagnostics: Vec::new(),
        stalls: Vec::new(),
        start_report,
        symmetry: symmetry_report,
        verification_k_call_indices: Vec::new(),
        memory_breakdown: memory::Breakdown {
            components_per_rank: Vec::new(),
            davidson_per_rank: Vec::new(),
        },
        kept_hx: kept_hx::Report::default(),
        ladder: None,
        qe_clock: Vec::new(),
        full_diagnostics: false,
        outcome: ScfOutcome {
            converged,
            result: scf_result,
        },
        records: Vec::new(),
        reference_stopped: converged,
        first_reference_stop: None,
        exit_reason: if converged {
            "mixed_basis_converged".into()
        } else {
            "mixed_basis_max_iterations".into()
        },
        setup: SetupTimings::default(),
        output: SetupTimings::default(),
        start_s: setup_time.as_secs_f64(),
        output_s: 0.0,
        verification_calls: Vec::new(),
        peak_payload_bytes_per_rank: Vec::new(),
    };

    Ok(Run::Scalar(Box::new(run)))
}

/// Exact analytic mixed-basis forces: Hellmann–Feynman on the augmentation grid
/// (`ewald + local + nonlocal + core`) plus exact Pulay force (`pulay_forces_at_k`).
pub(crate) fn forces(state: &ForceState<'_>) -> Result<ForceResult, ScfError> {
    if hubbard_stress::is_active_hubbard_state(state) {
        hubbard_stress::validate_qualified_pwao_hubbard_derivatives(state)?;
        let mut validated = crate::forces::validate(state)?;
        let res = hubbard_forces::staged_hubbard_forces_for_qualification(state)?;
        let hub_energy_ha = match &state.electronic {
            ElectronicState::Reference(r) => r.hubbard.as_ref().map(|h| h.ledger.energy_ha),
            _ => None,
        };
        validated
            .ledger
            .push(hubbard_stress::qualified_hubbard_ledger_entry(
                hub_energy_ha,
            ));
        return Ok(ForceResult {
            verification: validated.verification,
            ledger: validated.ledger,
            units: "Ha/Bohr",
            quantity: validated.quantity,
            values: res.values,
            ewald: res.ewald,
            local: res.local,
            nonlocal: res.nonlocal,
            core: res.core,
            solvation: None,
            embedding: None,
            mm_forces: None,
            pulay: Some(res.pulay),
            hubbard: Some(res.hubbard_projector),
            augmentation: None,
            net_force: res.net_force,
            maximum_absolute_component: res.maximum_absolute_component,
            elapsed: res.elapsed,
            band_passes: res.band_passes,
            timings: vec![("pwao_hubbard_forces", res.elapsed.as_secs_f64())],
        });
    }
    let start = Instant::now();
    let validated = crate::forces::validate(state)?;
    let mut timings = vec![("validate", start.elapsed().as_secs_f64())];
    let mut clock = Instant::now();
    let mut lap = |name: &'static str, timings: &mut Vec<(&'static str, f64)>| {
        timings.push((name, clock.elapsed().as_secs_f64()));
        clock = Instant::now();
    };

    let mb_cfg = state
        .options
        .mixed_basis
        .as_deref()
        .ok_or(ScfError::InvalidInput("mixed_basis configuration missing"))?;
    mb_cfg
        .validate(state.options.cutoff_hartree)
        .map_err(mb_err)?;

    type ForceStateParts<'a> = (
        &'a Array3<f64>,
        Vec<&'a [f64]>,
        Vec<(KPoint, &'a ComplexMatrix, &'a [f64])>,
        Option<&'a [ComplexMatrix]>,
    );
    let active_comm = crate::parallel::SharedComm::active();
    let local_state = (|| -> Result<ForceStateParts<'_>, ScfError> {
        let parts: ForceStateParts<'_> = match &state.electronic {
            ElectronicState::Fixed(r) => {
                if r.mixed_basis
                    .as_deref()
                    .is_some_and(|m| m.used_radial_cache)
                {
                    return Err(ScfError::InvalidInput(
                        "mixed_basis forces require direct-quadrature SCF; energy-only radial-table states cannot be reused for derivatives",
                    ));
                }
                (
                    &r.density,
                    r.k_points
                        .iter()
                        .map(|k| k.solution.eigenvalues.as_slice())
                        .collect(),
                    r.k_points
                        .iter()
                        .map(|k| (k.point, &k.solution.eigenvectors, r.occupations.as_slice()))
                        .collect(),
                    r.mixed_basis
                        .as_deref()
                        .map(|m| m.orbitals_mixed.unpolarized())
                        .transpose()?,
                )
            }
            ElectronicState::Reference(r) => {
                if r.density.len() != 1 || r.blocks.len() != 1 {
                    return Err(ScfError::InvalidInput(
                        "mixed_basis forces require unpolarized electronic state",
                    ));
                }
                if r.mixed_basis
                    .as_deref()
                    .is_some_and(|m| m.used_radial_cache)
                {
                    return Err(ScfError::InvalidInput(
                        "mixed_basis forces require direct-quadrature SCF; energy-only radial-table states cannot be reused for derivatives",
                    ));
                }
                (
                    &r.density[0],
                    r.blocks[0]
                        .iter()
                        .map(|b| b.eigenvalues_ha.as_slice())
                        .collect(),
                    r.blocks[0]
                        .iter()
                        .map(|b| (b.point, &b.orbitals, b.occupations.as_slice()))
                        .collect(),
                    r.mixed_basis
                        .as_deref()
                        .map(|m| m.orbitals_mixed.unpolarized())
                        .transpose()?,
                )
            }
            ElectronicState::Collinear(_) | ElectronicState::FiniteTemperature(_) => {
                return Err(ScfError::InvalidInput(
                    "mixed_basis forces support Fixed and Reference FermiDirac states only",
                ));
            }
        };
        if parts.3.is_some_and(|blocks| blocks.len() != parts.1.len()) {
            return Err(ScfError::InvalidInput(
                "mixed_basis forces: native orbital k-point count does not match delivered state",
            ));
        }
        Ok(parts)
    })();
    // Carry a rank-local channel or k-count error to peers before field collectives.
    let (density, k_evals, blocks, stored_mixed) = if let Some(comm) = active_comm.as_ref() {
        agree_local_result(comm, local_state, "mixed_basis force state")?
    } else {
        local_state?
    };

    let cell = state.cell;
    let volume = cell.volume_bohr3();
    let dims: [usize; 3] = density
        .shape()
        .try_into()
        .map_err(|_| ScfError::InvalidInput("mixed_basis forces: invalid density shape"))?;

    let PreparedAtoms {
        positions,
        mb_species,
        ions,
        electrons,
    } = build_species_and_positions(cell, state.atoms, state.potentials)?;
    let grouped_data = grouped_species_and_map(state.atoms, &positions, state.potentials)?;
    let species = grouped_data.as_species();
    let natoms = state.atoms.len();

    let density_basis_aug =
        basis_at_cutoff(state.options, cell, [0.0; 3], 4.0 * mb_cfg.ecut_aug_ha)?;
    let dg = FftGridSpec::new(&density_basis_aug, &density_basis_aug, Some(dims))?;

    let mut fft = FftPlan3d::new(dims)?;
    let mut reciprocal = Array3::zeros(dims);
    fft.to_reciprocal(&density.mapv(|x| Complex64::new(x, 0.0)), &mut reciprocal)?;
    let density_g = dg.gather(&reciprocal)?;
    lap("setup", &mut timings);

    // 1. Local ionic force on augmentation density sphere (grouped species -> unpermuted).
    let local_grouped =
        force_terms::local_or_core(&density_basis_aug, volume, &species, &density_g, false)?;
    let mut local = unpermute_forces(&local_grouped, &grouped_data.grouped_to_atom, natoms);
    lap("local", &mut timings);

    // 2. Effective local potential (needed for both NLCC core forces and Pulay residual).
    let (v_eff, mut core) = if let Some(comm) = active_comm.as_ref() {
        let (mut df, _) = DistFieldState::new_distributed_initial(
            comm,
            cell,
            dims,
            mb_cfg.ecut_aug_ha,
            state.options,
            &density_basis_aug,
            &dg,
            &species,
            electrons,
            false,
        )?;
        let n_planes = df.slice_planes(density)?;
        let f_eval = df.evaluate_fields(comm, cell, state.options, &n_planes, electrons)?;
        let v_eff_planes: Vec<f64> = df
            .ionic_planes
            .iter()
            .zip(&f_eval.vh_planes)
            .zip(&f_eval.vxc_planes)
            .map(|((&vi, &vh), &vx)| vi + vh + vx)
            .collect();
        let v_eff = df.fields.gather(comm, &v_eff_planes)?;
        let core = if df.core_planes.is_some() {
            let vxc_full = df.fields.gather(comm, &f_eval.vxc_planes)?;
            fft.to_reciprocal(&vxc_full.mapv(|x| Complex64::new(x, 0.0)), &mut reciprocal)?;
            let core_grouped = force_terms::local_or_core(
                &density_basis_aug,
                volume,
                &species,
                &dg.gather(&reciprocal)?,
                true,
            )?;
            unpermute_forces(&core_grouped, &grouped_data.grouped_to_atom, natoms)
        } else {
            vec![[0.0; 3]; natoms]
        };
        (v_eff, core)
    } else {
        let ionic_g_vec = ionic_local(&density_basis_aug, volume, &species)?;
        let mut ionic_real_c = Array3::zeros(dims);
        fft.to_real(&dg.scatter(&ionic_g_vec)?, &mut ionic_real_c)?;
        let ionic_real = ionic_real_c.mapv(|z| z.re);

        let core_density =
            density::core_density(&density_basis_aug, &dg, volume, &species, &mut fft)?;
        let h_grid = hartree::evaluate_compensated(density, cell, &mut fft)?;
        let mut xc_scratch = Array3::zeros(dims);
        let xc_grid = state.options.evaluate_xc(
            density,
            core_density.as_ref(),
            &mut xc_scratch,
            cell,
            &mut fft,
            state.density_floor,
        )?;

        let core = if core_density.is_some() {
            fft.to_reciprocal(
                &xc_grid.potential.mapv(|x| Complex64::new(x, 0.0)),
                &mut reciprocal,
            )?;
            let core_grouped = force_terms::local_or_core(
                &density_basis_aug,
                volume,
                &species,
                &dg.gather(&reciprocal)?,
                true,
            )?;
            unpermute_forces(&core_grouped, &grouped_data.grouped_to_atom, natoms)
        } else {
            vec![[0.0; 3]; natoms]
        };
        let mut v_eff = Array3::zeros(dims);
        for (((dst, &v_ion), &v_h), &v_xc) in v_eff
            .iter_mut()
            .zip(&ionic_real)
            .zip(&h_grid.potential)
            .zip(&xc_grid.potential)
        {
            *dst = v_ion + v_h.re + v_xc;
        }
        (v_eff, core)
    };
    lap("core", &mut timings);

    // 3. Ewald ionic force.
    let mut ewald = ewald::forces(cell, &ions, EwaldOptions::default())?;
    lap("ewald", &mut timings);

    // 4. Augmentation-basis nonlocal force + exact analytic Pulay force per k-point.
    let threads = state.options.threads.max(1);
    let pool = WorkerPool::new(threads)
        .map_err(|e| ScfError::Numerical(format!("mixed_basis forces worker pool: {e}")))?;
    let mut nonlocal = vec![[0.0; 3]; natoms];
    let mut pulay = vec![[0.0; 3]; natoms];
    let mut band_passes = 0usize;

    for (ik, &(point, psi_aug, occupations)) in blocks.iter().enumerate() {
        let basis_pw = basis_at_cutoff(
            state.options,
            cell,
            point.fractional,
            state.options.cutoff_hartree,
        )?;
        let basis_aug = basis_at_cutoff(state.options, cell, point.fractional, mb_cfg.ecut_aug_ha)?;
        let grid_aug = FftGridSpec::new(&basis_aug, &density_basis_aug, Some(dims))?;
        let space = if let Some(comm) = active_comm.as_ref() {
            MixedBasisSpace::new_distributed(
                comm,
                cell,
                &basis_pw,
                &basis_aug,
                state.atoms,
                &mb_species,
                mb_cfg,
            )
            .map_err(mb_err)?
        } else {
            MixedBasisSpace::new(
                cell,
                &basis_pw,
                &basis_aug,
                state.atoms,
                &mb_species,
                mb_cfg,
            )
            .map_err(mb_err)?
        };

        let u_k = stored_mixed.and_then(|s| s.get(ik));
        let psi_matches_u = u_k.is_some();
        // Match the pre-existing `NonlocalOperator::new` default quadrature (`Simpson3_8`);
        // `crate::forces::validate` above already fails closed on non-default radial conventions,
        // and `local_or_core` / `MixedBasisSpace` likewise use the default convention.
        let force_radial_rule = dft_upf::radial::RadialEvenRule::Simpson3_8;
        let (nl_grouped, pulay_k) = if let Some(comm) = active_comm.as_ref() {
            let (nl_aug, aug_range) = agree_local_result(
                comm,
                (|| -> Result<_, ScfError> {
                    let aug_range =
                        owned_aug_rows_range(basis_aug.vectors().len(), comm.rank(), comm.size());
                    let my_aug_rows: Vec<usize> = aug_range.clone().collect();
                    let nl_aug = NonlocalOperator::new_owned_rows_only_with_rule(
                        &basis_aug,
                        volume,
                        &species,
                        force_radial_rule,
                        &my_aug_rows,
                    )?;
                    Ok((nl_aug, aug_range))
                })(),
                "mixed_basis forces owned nonlocal setup",
            )?;
            nonlocal_and_pulay_forces_at_k_distributed(
                comm,
                &space,
                &basis_aug,
                grid_aug,
                v_eff.clone(),
                &nl_aug,
                aug_range,
                psi_aug,
                u_k,
                psi_matches_u,
                k_evals[ik],
                occupations,
                point.weight,
                mb_cfg.truncation_force_policy,
                threads,
                pool.clone(),
            )
            .map_err(mb_err)?
        } else {
            let n_aug = basis_aug.vectors().len();
            let aug_range = 0..n_aug;
            let my_aug_rows: Vec<usize> = aug_range.clone().collect();
            let nl_aug = NonlocalOperator::new_owned_rows_only_with_rule(
                &basis_aug,
                volume,
                &species,
                force_radial_rule,
                &my_aug_rows,
            )?;
            nonlocal_and_pulay_forces_at_k_distributed(
                &crate::refscf::metric::Serial,
                &space,
                &basis_aug,
                grid_aug,
                v_eff.clone(),
                &nl_aug,
                aug_range,
                psi_aug,
                u_k,
                psi_matches_u,
                k_evals[ik],
                occupations,
                point.weight,
                mb_cfg.truncation_force_policy,
                threads,
                pool.clone(),
            )
            .map_err(mb_err)?
        };
        let nl_k = unpermute_forces(&nl_grouped, &grouped_data.grouped_to_atom, natoms);
        for (acc, f) in nonlocal.iter_mut().zip(nl_k) {
            for a in 0..3 {
                acc[a] += f[a];
            }
        }
        for (acc, f) in pulay.iter_mut().zip(pulay_k) {
            for a in 0..3 {
                acc[a] += f[a];
            }
        }
        band_passes += occupations.len();
    }
    lap("nonlocal_and_pulay", &mut timings);

    let symmetrize_clock = Instant::now();
    for term in [&mut ewald, &mut local, &mut nonlocal, &mut core, &mut pulay] {
        crate::forces::symmetrize(state.cell, term, state.symmetry)?;
    }
    let mut result = crate::forces::assemble_with_pulay(
        validated,
        ewald,
        local,
        nonlocal,
        core,
        None,
        None,
        None,
        Some(pulay),
        band_passes,
        timings,
        start,
    )?;
    result
        .timings
        .push(("symmetrize", symmetrize_clock.elapsed().as_secs_f64()));
    Ok(result)
}

/// Complete frozen-Miller analytic stress tensor for mixed-basis states:
/// Hellmann-Feynman augmentation-basis stress (kinetic, local, nonlocal, Hartree,
/// XC, NLCC core, Ewald) plus exact analytic mixed-basis Pulay stress
/// (including exact Daleckii-Krein truncation correction when enabled).
///
/// Qualified nonmagnetic norm-conserving Fermi-Dirac `symmetry=off` `lda-pw`/`pbe`
/// `Verification::FixedPoint` PW+AO active-`U` (`Atomic` / `OrthoAtomic`) states
/// are admitted for frozen-Miller stress (`PulayAssessmentMode::Off`) via
/// [`hubbard_stress::validate_qualified_pwao_hubbard_derivatives`]. `Functional::LdaPz`,
/// `PulayAssessmentMode::CutoffScan`, pure-PW active-`U` (pending `#78/#208`),
/// collinear spin, USPP/PAW, `symmetry != off`, and `Verification::Off` remain
/// strictly fail-closed.
pub(crate) fn stress(state: &ForceState<'_>) -> Result<crate::stress::StressResult, ScfError> {
    if hubbard_stress::is_active_hubbard_state(state) {
        hubbard_stress::validate_qualified_pwao_hubbard_derivatives(state)?;
        return stress_inner(state, true).map(|r| r.stress);
    }
    stress_inner(state, false).map(|r| r.stress)
}

/// Qualification entry point for PW+AO DFT+U frozen-Miller analytic stress returning
/// both the full [`crate::stress::StressResult`] and diagnostic gauge/projector terms
/// (`#200 §4`).
///
/// Public `api::solve(..., stress=true)` and `dft_engine::stress::frozen_stress`
/// admit only the qualified nonmagnetic NC FD `symmetry=off` `lda-pw`/`pbe`
/// `Verification::FixedPoint` PW+AO active-`U` scope; `Functional::LdaPz`,
/// `PulayAssessmentMode::CutoffScan`, pure-PW active-`U` (`#78/#208`), collinear
/// spin, USPP/PAW, symmetry, and unverified states remain strictly fail-closed.
pub fn staged_hubbard_stress_for_qualification(
    state: &ForceState<'_>,
) -> Result<hubbard_stress::StagedHubbardStressResult, ScfError> {
    stress_inner(state, true)
}

fn stress_inner(
    state: &ForceState<'_>,
    allow_staged_hubbard: bool,
) -> Result<hubbard_stress::StagedHubbardStressResult, ScfError> {
    if !allow_staged_hubbard {
        hubbard_stress::reject_active_hubbard_public_stress(state)?;
    }
    let hubbard_active = allow_staged_hubbard && hubbard_stress::is_active_hubbard_state(state);

    let start = Instant::now();
    let validated = crate::forces::validate(state)?;
    let mut timings = vec![("validate", start.elapsed().as_secs_f64())];
    let mut clock = Instant::now();
    let mut lap = |name: &'static str, timings: &mut Vec<(&'static str, f64)>| {
        timings.push((name, clock.elapsed().as_secs_f64()));
        clock = Instant::now();
    };

    let mb_cfg = state
        .options
        .mixed_basis
        .as_deref()
        .ok_or(ScfError::InvalidInput("mixed_basis stress: missing config"))?;

    let densities = state.electronic.densities()?;
    if densities.len() != 1 {
        return Err(ScfError::InvalidInput(
            "mixed_basis stress requires unpolarized density",
        ));
    }
    let density = densities[0];
    let blocks = state.electronic.blocks();

    let (stored_mixed, k_evals): (Option<&[ComplexMatrix]>, Vec<&[f64]>) = match &state.electronic {
        ElectronicState::Fixed(r) => {
            if r.mixed_basis
                .as_deref()
                .is_some_and(|m| m.used_radial_cache)
            {
                return Err(ScfError::InvalidInput(
                    "mixed_basis stress requires direct-quadrature SCF; energy-only radial-table states cannot be reused for derivatives",
                ));
            }
            (
                r.mixed_basis
                    .as_deref()
                    .map(|m| m.orbitals_mixed.unpolarized())
                    .transpose()?,
                r.k_points
                    .iter()
                    .map(|k| k.solution.eigenvalues.as_slice())
                    .collect(),
            )
        }
        ElectronicState::Reference(r) => {
            if r.blocks.len() != 1 {
                return Err(ScfError::InvalidInput(
                    "mixed_basis stress requires single spin channel",
                ));
            }
            if r.mixed_basis
                .as_deref()
                .is_some_and(|m| m.used_radial_cache)
            {
                return Err(ScfError::InvalidInput(
                    "mixed_basis stress requires direct-quadrature SCF; energy-only radial-table states cannot be reused for derivatives",
                ));
            }
            (
                r.mixed_basis
                    .as_deref()
                    .map(|m| m.orbitals_mixed.unpolarized())
                    .transpose()?,
                r.blocks[0]
                    .iter()
                    .map(|b| b.eigenvalues_ha.as_slice())
                    .collect(),
            )
        }
        _ => {
            return Err(ScfError::InvalidInput(
                "mixed_basis stress requires fixed or reference electronic state",
            ));
        }
    };
    if stored_mixed.is_some_and(|sm| sm.len() != k_evals.len()) {
        return Err(ScfError::InvalidInput(
            "mixed_basis stress: native orbital k-point count does not match delivered state",
        ));
    }

    let cell = state.cell;
    let volume = cell.volume_bohr3();
    let dims: [usize; 3] = density
        .shape()
        .try_into()
        .map_err(|_| ScfError::InvalidInput("mixed_basis stress: invalid density shape"))?;

    let PreparedAtoms {
        positions,
        mb_species,
        ions,
        electrons: _,
    } = build_species_and_positions(cell, state.atoms, state.potentials)?;
    let grouped_data = grouped_species_and_map(state.atoms, &positions, state.potentials)?;
    let species = grouped_data.as_species();
    let active_comm = crate::parallel::SharedComm::active();

    let density_basis_aug =
        basis_at_cutoff(state.options, cell, [0.0; 3], 4.0 * mb_cfg.ecut_aug_ha)?;
    let dg = FftGridSpec::new(&density_basis_aug, &density_basis_aug, Some(dims))?;

    let mut fft = FftPlan3d::new(dims)?;
    let mut reciprocal = Array3::zeros(dims);
    fft.to_reciprocal(&density.mapv(|x| Complex64::new(x, 0.0)), &mut reciprocal)?;
    let density_g = dg.gather(&reciprocal)?;
    lap("setup", &mut timings);

    let shells = crate::forces::shell_values(&species, &density_basis_aug, volume, true)?;
    lap("shells", &mut timings);

    // 1. Local ionic stress on augmentation density sphere.
    let local = stress_terms::local_or_core_cached(
        &density_basis_aug,
        volume,
        &species,
        &density_g,
        false,
        shells.as_ref(),
    )?;
    lap("local", &mut timings);

    // 2. Hartree stress + potential for v_eff.
    let hartree = stress_terms::hartree(density, cell, &mut fft)?;
    let h_grid = hartree::evaluate_compensated(density, cell, &mut fft)?;
    lap("hartree", &mut timings);

    // 3. NLCC core density + XC stress (including PBE metric) + v_eff for Pulay residual.
    let core_density = density::core_density_cached(
        &density_basis_aug,
        &dg,
        volume,
        &species,
        &mut fft,
        shells.as_ref(),
    )?;
    let mut xc_scratch = Array3::zeros(dims);
    let (xc_grid, metric) = state.options.evaluate_xc_for_derivatives(
        density,
        core_density.as_ref(),
        &mut xc_scratch,
        cell,
        &mut fft,
        state.density_floor,
        true,
    )?;
    let mut xc = if let Some(metric) = metric {
        metric
    } else if state.options.functional == Functional::Pbe {
        let mut combined = density.clone();
        if let Some(c) = &core_density {
            combined += c;
        }
        if let Some(floor) = state.density_floor {
            combined.mapv_inplace(|v| v.max(floor));
        }
        if state.options.pw92_prefactor == crate::Pw92Prefactor::Original {
            dft_physics::gga::stress_metric_pw92(
                state.options.pw92_prefactor,
                &combined,
                cell,
                &mut fft,
            )?
        } else {
            dft_physics::gga::stress_metric(&combined, cell, &mut fft)?
        }
    } else {
        [[0.0; 3]; 3]
    };
    let xc_diag = (xc_grid.energy.0 - xc_grid.potential_integral.0) / volume;
    for (a, row) in xc.iter_mut().enumerate() {
        row[a] += xc_diag;
    }
    lap("xc", &mut timings);

    let core = if core_density.is_some() {
        fft.to_reciprocal(
            &xc_grid.potential.mapv(|x| Complex64::new(x, 0.0)),
            &mut reciprocal,
        )?;
        stress_terms::local_or_core_cached(
            &density_basis_aug,
            volume,
            &species,
            &dg.gather(&reciprocal)?,
            true,
            shells.as_ref(),
        )?
    } else {
        [[0.0; 3]; 3]
    };
    lap("core", &mut timings);

    // Build effective local potential v_eff = v_ion + v_H + v_xc on augmentation grid for Pulay residual.
    let ionic_g_vec = ionic_local(&density_basis_aug, volume, &species)?;
    let mut ionic_real_c = Array3::zeros(dims);
    fft.to_real(&dg.scatter(&ionic_g_vec)?, &mut ionic_real_c)?;
    let mut v_eff = Array3::zeros(dims);
    for (((dst, v_ion), &v_h), &v_xc) in v_eff
        .iter_mut()
        .zip(ionic_real_c.iter())
        .zip(&h_grid.potential)
        .zip(&xc_grid.potential)
    {
        *dst = v_ion.re + v_h.re + v_xc;
    }

    // 4. Ewald stress.
    let ewald = ewald::stress(cell, &ions, EwaldOptions::default())?;
    lap("ewald", &mut timings);

    // Prebuild augmentation bases per k-point (shared by Hubbard context and k-loop).
    let bases_aug: Vec<PlaneWaveBasis> = blocks
        .iter()
        .map(|&(point, _, _)| {
            basis_at_cutoff(state.options, cell, point.fractional, mb_cfg.ecut_aug_ha)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut hubbard_ctx = if hubbard_active {
        Some(hubbard_stress::HubbardStressContext::build(
            state, &blocks, &bases_aug,
        )?)
    } else {
        None
    };

    // 5. Kinetic, nonlocal, exact analytic mixed-basis Pulay, and (staged) Hubbard stress per k-point.
    let threads = state.options.threads.max(1);
    let pool = WorkerPool::new(threads)
        .map_err(|e| ScfError::Numerical(format!("mixed_basis stress worker pool: {e}")))?;
    let mut kinetic = [[0.0_f64; 3]; 3];
    let mut nonlocal = [[0.0_f64; 3]; 3];
    let mut pulay = [[0.0_f64; 3]; 3];
    let mut hubbard = [[0.0_f64; 3]; 3];
    let mut gauge_max_chi_dag_r_comp_norm = 0.0_f64;
    let mut band_passes = 0usize;
    let tables = crate::forces::projector_tables(state, &species, blocks.len(), true)?;
    let per_atom = crate::forces::tables_per_atom(&species, &tables);

    let add_tensor = |dst: &mut [[f64; 3]; 3], src: &[[f64; 3]; 3]| {
        for (d, s) in dst.iter_mut().flatten().zip(src.iter().flatten()) {
            *d += *s;
        }
    };

    for (ik, (&(point, psi_aug, occupations), basis_aug)) in
        blocks.iter().zip(&bases_aug).enumerate()
    {
        let basis_pw = basis_at_cutoff(
            state.options,
            cell,
            point.fractional,
            state.options.cutoff_hartree,
        )?;
        let grid_aug = FftGridSpec::new(basis_aug, &density_basis_aug, Some(dims))?;
        let space = if let Some(comm) = active_comm.as_ref() {
            MixedBasisSpace::new_distributed(
                comm,
                cell,
                &basis_pw,
                basis_aug,
                state.atoms,
                &mb_species,
                mb_cfg,
            )
            .map_err(mb_err)?
        } else {
            MixedBasisSpace::new(cell, &basis_pw, basis_aug, state.atoms, &mb_species, mb_cfg)
                .map_err(mb_err)?
        };

        let nl_aug = NonlocalOperator::new(basis_aug, volume, &species)?;
        let active: Vec<usize> = occupations
            .iter()
            .enumerate()
            .filter_map(|(b, &f)| (f > 0.0).then_some(b))
            .collect();

        if let Some(comm) = active_comm.as_ref() {
            if let Some(ctx) = hubbard_ctx.as_ref() {
                let aug_range =
                    owned_aug_rows_range(basis_aug.vectors().len(), comm.rank(), comm.size());
                let h_part = ctx.projector_strain_stress_at_k_distributed(
                    comm,
                    ik,
                    basis_aug,
                    aug_range,
                    volume,
                    psi_aug,
                    occupations,
                    point.weight,
                    state.options.radial_even_rule,
                )?;
                add_tensor(&mut hubbard, &h_part);
            }

            let counts = dft_mpi::block_counts(active.len(), comm.size());
            let disps = dft_mpi::block_displacements(&counts);
            let r = comm.rank();
            let mine = &active[disps[r]..disps[r] + counts[r]];

            type LocalStressQuad = ([[f64; 3]; 3], [[f64; 3]; 3], [[f64; 3]; 3], f64);
            let local_res = (|| -> Result<LocalStressQuad, ScfError> {
                if !mine.is_empty() {
                    let mut psi_mine = ComplexMatrix::zeros(psi_aug.rows(), mine.len())
                        .map_err(|e| ScfError::Numerical(e.to_string()))?;
                    let mut w_mine = Vec::with_capacity(mine.len());
                    let mut occ_mine = Vec::with_capacity(mine.len());
                    let mut eval_mine = Vec::with_capacity(mine.len());
                    for (loc, &b) in mine.iter().enumerate() {
                        psi_mine.column_mut(loc).copy_from_slice(psi_aug.column(b));
                        occ_mine.push(occupations[b]);
                        w_mine.push(occupations[b] * point.weight);
                        eval_mine.push(k_evals[ik][b]);
                    }
                    let cols_mine: Vec<&[Complex64]> =
                        (0..mine.len()).map(|j| psi_mine.column(j)).collect();
                    let k_part = kinetic::stress(basis_aug, &cols_mine, &w_mine, volume)?;
                    let (_, nl_part) = stress_terms::nonlocal_k_derivatives(
                        basis_aug, volume, &species, &per_atom, &psi_mine, &w_mine, true,
                    )?;
                    let ham_aug =
                        Hamiltonian::new_with_grid(basis_aug, grid_aug, v_eff.clone(), nl_aug)?
                            .with_band_pool(threads, pool.clone())?;
                    let u_mine = if let Some(stored) = stored_mixed.and_then(|s| s.get(ik)) {
                        let mut u = ComplexMatrix::zeros(stored.rows(), mine.len())
                            .map_err(|e| ScfError::Numerical(e.to_string()))?;
                        for (loc, &b) in mine.iter().enumerate() {
                            u.column_mut(loc).copy_from_slice(stored.column(b));
                        }
                        u
                    } else {
                        space.project_block(&psi_mine).map_err(mb_err)?
                    };
                    let v_u_psi_mine = if let Some(ctx) = hubbard_ctx.as_mut() {
                        Some(ctx.apply_v_u_aug(ik, &psi_mine)?)
                    } else {
                        None
                    };
                    let (p_part, gauge_part) = pulay_stress_at_k_with_extra_v_psi(
                        &space,
                        &ham_aug,
                        v_u_psi_mine.as_ref(),
                        cell,
                        state.atoms,
                        &mb_species,
                        mb_cfg,
                        &u_mine,
                        &eval_mine,
                        &occ_mine,
                        point.weight,
                    )
                    .map_err(mb_err)?;
                    Ok((k_part, nl_part, p_part, gauge_part.max_chi_dag_r_comp_norm))
                } else if !active.is_empty() {
                    // Still validate TruncationForcePolicy on empty-band ranks so all ranks agree.
                    let ham_aug =
                        Hamiltonian::new_with_grid(basis_aug, grid_aug, v_eff.clone(), nl_aug)?;
                    let u_zero = ComplexMatrix::zeros(space.n_mixed(), 1)
                        .map_err(|e| ScfError::Numerical(e.to_string()))?;
                    let (p_part, _) = pulay_stress_at_k_with_extra_v_psi(
                        &space,
                        &ham_aug,
                        None,
                        cell,
                        state.atoms,
                        &mb_species,
                        mb_cfg,
                        &u_zero,
                        &[0.0],
                        &[0.0],
                        point.weight,
                    )
                    .map_err(mb_err)?;
                    Ok(([[0.0; 3]; 3], [[0.0; 3]; 3], p_part, 0.0))
                } else {
                    Ok(([[0.0; 3]; 3], [[0.0; 3]; 3], [[0.0; 3]; 3], 0.0))
                }
            })();

            let (k_loc, nl_loc, p_loc, gauge_loc) =
                agree_local_result(comm, local_res, "mixed_basis stress")?;
            let mut send = Vec::with_capacity(27);
            send.extend(k_loc.iter().flatten().copied());
            send.extend(nl_loc.iter().flatten().copied());
            send.extend(p_loc.iter().flatten().copied());
            let mut recv = vec![0.0_f64; 27];
            comm.tree_sum_f64(&send, &mut recv)
                .map_err(|e| ScfError::Numerical(format!("mixed_basis stress sum: {e}")))?;
            for a in 0..3 {
                for b in 0..3 {
                    kinetic[a][b] += recv[3 * a + b];
                    nonlocal[a][b] += recv[9 + 3 * a + b];
                    pulay[a][b] += recv[18 + 3 * a + b];
                }
            }
            let ones = vec![1usize; comm.size()];
            let mut all_gauges = vec![0.0_f64; comm.size()];
            comm.allgatherv_f64(&[gauge_loc], &ones, &mut all_gauges)
                .map_err(|e| {
                    ScfError::Numerical(format!("mixed_basis stress gauge gather: {e}"))
                })?;
            for &g in &all_gauges {
                gauge_max_chi_dag_r_comp_norm = gauge_max_chi_dag_r_comp_norm.max(g);
            }
        } else {
            let w_occ: Vec<f64> = occupations.iter().map(|&f| f * point.weight).collect();
            let cols: Vec<&[Complex64]> = (0..psi_aug.cols()).map(|j| psi_aug.column(j)).collect();
            let k_part = kinetic::stress(basis_aug, &cols, &w_occ, volume)?;
            add_tensor(&mut kinetic, &k_part);
            let (_, nl_part) = stress_terms::nonlocal_k_derivatives(
                basis_aug, volume, &species, &per_atom, psi_aug, &w_occ, true,
            )?;
            add_tensor(&mut nonlocal, &nl_part);

            let ham_aug = Hamiltonian::new_with_grid(basis_aug, grid_aug, v_eff.clone(), nl_aug)?
                .with_band_pool(threads, pool.clone())?;
            let u_mixed_owned;
            let u_mixed = if let Some(stored) = stored_mixed.and_then(|s| s.get(ik)) {
                stored
            } else {
                u_mixed_owned = space.project_block(psi_aug).map_err(mb_err)?;
                &u_mixed_owned
            };
            let v_u_psi = if let Some(ctx) = hubbard_ctx.as_mut() {
                let h_part = ctx.projector_strain_stress_at_k(
                    ik,
                    basis_aug,
                    volume,
                    psi_aug,
                    occupations,
                    point.weight,
                    state.options.radial_even_rule,
                )?;
                add_tensor(&mut hubbard, &h_part);
                Some(ctx.apply_v_u_aug(ik, psi_aug)?)
            } else {
                None
            };
            let (p_part, gauge_part) = pulay_stress_at_k_with_extra_v_psi(
                &space,
                &ham_aug,
                v_u_psi.as_ref(),
                cell,
                state.atoms,
                &mb_species,
                mb_cfg,
                u_mixed,
                k_evals[ik],
                occupations,
                point.weight,
            )
            .map_err(mb_err)?;
            add_tensor(&mut pulay, &p_part);
            gauge_max_chi_dag_r_comp_norm =
                gauge_max_chi_dag_r_comp_norm.max(gauge_part.max_chi_dag_r_comp_norm);
        }
        band_passes += occupations.len();
    }
    lap("kinetic_nonlocal_pulay", &mut timings);

    let mut parts = vec![
        ("kinetic", kinetic),
        ("local", local),
        ("nonlocal", nonlocal),
        ("hartree", hartree),
        ("xc", xc),
        ("core", core),
        ("ewald", ewald),
        ("entropy", [[0.0; 3]; 3]),
        ("pulay", pulay),
    ];
    if hubbard_active {
        parts.push(("hubbard", hubbard));
    }
    let mut raw = [[0.0; 3]; 3];
    for (_, part) in &parts {
        add_tensor(&mut raw, part);
    }
    let antisymmetric =
        std::array::from_fn(|a| std::array::from_fn(|b| 0.5 * (raw[a][b] - raw[b][a])));
    let antisymmetric_norm = antisymmetric
        .iter()
        .flatten()
        .map(|v| v * v)
        .sum::<f64>()
        .sqrt();
    if !antisymmetric_norm.is_finite() || antisymmetric_norm >= 1e-10 {
        return Err(ScfError::Numerical(format!(
            "stress: antisymmetric norm {antisymmetric_norm:e} Ha/Bohr^3 exceeds 1e-10"
        )));
    }
    let mut values = [[0.0; 3]; 3];
    for (_, part) in &mut parts {
        *part = crate::stress::symmetrize(cell, part, state.symmetry);
        let sym = std::array::from_fn(|a| std::array::from_fn(|b| 0.5 * (part[a][b] + part[b][a])));
        *part = sym;
        add_tensor(&mut values, part);
    }
    if values.iter().flatten().any(|v| !v.is_finite()) {
        return Err(ScfError::NonFinite);
    }
    let hubbard_projector_stress = parts
        .iter()
        .find(|(name, _)| *name == "hubbard")
        .map_or([[0.0; 3]; 3], |(_, t)| *t);

    let mut ledger = validated.ledger;
    for entry in &mut ledger {
        entry.stress_available = entry.term_id != "solvation"
            && entry.term_id != "embedding"
            && entry.term_id != "chemical_potential"
            && entry.term_id != "hubbard";
        entry.owner = match entry.term_id {
            "local" | "nonlocal" | "core" | "hartree" => "physics::stress",
            "xc" => "physics::xc/gga/spin",
            "pulay" => "physics::mixed_basis",
            _ => entry.owner,
        };
        entry.reason = if entry.term_id == "entropy" {
            "stationary F at fixed theta,N,M: no explicit entropy strain term"
        } else if entry.term_id == "pulay" {
            "complete mixed-basis frozen-Miller Pulay strain derivative"
        } else if entry.term_id == "solvation" {
            "analytic solvation stress unavailable in Phase B1"
        } else if entry.term_id == "embedding" {
            "analytic embedding stress unavailable in Track C"
        } else if entry.term_id == "chemical_potential" {
            "analytic grand-potential stress unavailable in Phase B2"
        } else if entry.term_id == "hubbard" {
            "analytic Hubbard stress unavailable in DFTU-1"
        } else {
            "complete NC frozen-Miller strain derivative"
        };
    }
    if hubbard_active {
        if let Some(entry) = ledger.iter_mut().find(|e| e.term_id == "hubbard") {
            *entry = hubbard_stress::staged_hubbard_ledger_entry();
        } else {
            ledger.push(hubbard_stress::staged_hubbard_ledger_entry());
        }
    }
    let missing: Vec<_> = ledger
        .iter()
        .filter(|e| e.active && !e.stress_available)
        .map(|e| e.term_id)
        .collect();
    if !missing.is_empty() {
        return Err(ScfError::Numerical(format!(
            "observables.stress: incomplete derivative coverage: {}",
            missing.join(", ")
        )));
    }

    let stress = crate::stress::StressResult {
        verification: validated.verification,
        units: "Ha/Bohr^3",
        quantity: validated.quantity,
        basis_protocol: "frozen_miller_set",
        cutoff_ha: state.options.cutoff_hartree,
        strain_steps: &[],
        values,
        symmetric: values,
        antisymmetric,
        antisymmetric_norm,
        pressure: -(0..3).map(|a| values[a][a]).sum::<f64>() / 3.0,
        terms: parts,
        ledger,
        pulay: None,
        elapsed: start.elapsed(),
        band_passes,
        precondition_force_band_passes: 0,
        timings,
    };

    Ok(hubbard_stress::StagedHubbardStressResult {
        stress,
        gauge_max_chi_dag_r_comp_norm,
        hubbard_projector_stress,
        hubbard_active,
    })
}

#[cfg(test)]
mod channel_storage_tests {
    use super::*;

    fn block(rows: usize, cols: usize, marker: f64) -> ComplexMatrix {
        ComplexMatrix::new(rows, cols, vec![Complex64::new(marker, -0.0); rows * cols]).unwrap()
    }

    #[test]
    fn scalar_storage_preserves_bits_and_never_exposes_spin_channels() {
        let source = vec![block(3, 2, 0.25), block(5, 2, -0.75)];
        let stored = MixedBasisOrbitals::from_unpolarized(source.clone()).unwrap();
        for (a, b) in stored.unpolarized().unwrap().iter().zip(&source) {
            for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
                assert_eq!(
                    (x.re.to_bits(), x.im.to_bits()),
                    (y.re.to_bits(), y.im.to_bits())
                );
            }
        }
        assert!(stored.channel(MixedBasisChannel::Up).is_none());
        assert!(stored.channel(MixedBasisChannel::Down).is_none());
    }

    #[test]
    fn spin_channels_and_k_order_remain_distinct() {
        let stored = MixedBasisOrbitals::from_collinear(
            vec![block(3, 2, 1.0), block(5, 2, 2.0)],
            vec![block(3, 2, 3.0), block(5, 2, 4.0)],
        )
        .unwrap();
        let up = stored.channel(MixedBasisChannel::Up).unwrap();
        let down = stored.channel(MixedBasisChannel::Down).unwrap();
        assert_eq!((up[0][(0, 0)].re, up[1][(0, 0)].re), (1.0, 2.0));
        assert_eq!((down[0][(0, 0)].re, down[1][(0, 0)].re), (3.0, 4.0));
        assert!(stored.channel(MixedBasisChannel::Total).is_none());
        assert!(stored.unpolarized().is_err());
    }

    #[test]
    fn mismatched_spin_spaces_bands_and_k_counts_are_rejected() {
        for down in [
            vec![block(4, 2, 0.0)],
            vec![block(3, 1, 0.0)],
            vec![block(3, 2, 0.0), block(3, 2, 0.0)],
        ] {
            assert!(MixedBasisOrbitals::from_collinear(vec![block(3, 2, 0.0)], down).is_err());
        }
    }

    #[test]
    fn malformed_or_nonfinite_native_blocks_are_rejected() {
        for blocks in [
            vec![],
            vec![block(0, 0, 0.0)],
            vec![block(1, 2, 0.0)],
            vec![block(3, 2, 0.0), block(3, 1, 0.0)],
            vec![block(3, 2, f64::NAN)],
            vec![block(3, 2, f64::INFINITY)],
        ] {
            assert!(MixedBasisOrbitals::from_unpolarized(blocks).is_err());
        }
        let mut imaginary_nan = block(3, 2, 0.0);
        imaginary_nan[(0, 0)].im = f64::NAN;
        assert!(
            MixedBasisOrbitals::from_collinear(vec![block(3, 2, 0.0)], vec![imaginary_nan])
                .is_err()
        );
    }
}

#[cfg(test)]
mod mpi_failure_agreement_tests {
    use super::*;
    use dft_physics::mixed_basis::{AoEnrichmentMode, GaussianShellSpec, MixedBasisConfig};

    fn make_tiny_space() -> MixedBasisSpace {
        let cell =
            Cell::from_user_rows_bohr([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]).unwrap();
        let atoms = vec![Atom::new("He", [0.25, 0.25, 0.25])];
        let pp = dft_upf::parse_upf(
            r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC UNIT TEST</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="He"
pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F"
has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PZ"
z_valence="2" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="0" l_max_rho="0"
l_local="-1" mesh_size="5" number_of_wfc="0" number_of_proj="0"/>
<PP_MESH dx="0.5" mesh="5" xmin="0" rmax="4" zmesh="1"><PP_R>0.0 0.5 1.0 2.0 4.0</PP_R><PP_RAB>0.5 0.5 0.75 1.5 2.0</PP_RAB></PP_MESH>
<PP_LOCAL>-4.0 -2.0 -1.0 -0.5 -0.25</PP_LOCAL>
<PP_NONLOCAL></PP_NONLOCAL>
<PP_RHOATOM>0.0 0.0 0.0 0.0 0.0</PP_RHOATOM></UPF>"#,
        )
        .unwrap();
        let basis_pw = PlaneWaveBasis::at_k(&cell, Hartree(1.5), [0.0; 3]).unwrap();
        let basis_aug = PlaneWaveBasis::at_k(&cell, Hartree(3.0), [0.0; 3]).unwrap();
        let cfg = MixedBasisConfig {
            ecut_aug_ha: 3.0,
            enrichment: AoEnrichmentMode::ContractedGaussian(vec![GaussianShellSpec {
                species: "He".into(),
                l: 0,
                alpha_bohr_inv2: 1.0,
            }]),
            ..MixedBasisConfig::new(3.0)
        };
        let sp = [MixedBasisSpecies {
            label: "He",
            potential: &pp,
        }];
        MixedBasisSpace::new(&cell, &basis_pw, &basis_aug, &atoms, &sp, &cfg).unwrap()
    }

    fn run_lift_fault_suite<K: Collective>(comm: &K) {
        assert!(comm.size() >= 2, "need at least 2 ranks");
        let space = make_tiny_space();
        let n_m = space.n_mixed();
        let nbands = comm.size();
        let rank = comm.rank();

        // Fault A: rank 1 has NaN in its owned band column; all other ranks have clean finite columns.
        let mut u_nan = ComplexMatrix::zeros(n_m, nbands).unwrap();
        for b in 0..nbands {
            u_nan[(0, b)] = Complex64::new(1.0, 0.0);
        }
        if rank == 1 {
            u_nan[(0, 1)] = Complex64::new(f64::NAN, 0.0);
        }
        let res_nan = lift_block_mpi(comm, &space, &u_nan);
        let err_nan = res_nan
            .expect_err("lift_block_mpi must fail cleanly on all ranks when rank 1 has NaN")
            .to_string();
        println!(
            "[rank {rank}/{}] lift_block_mpi NaN fault -> Err({err_nan})",
            comm.size()
        );
        if rank == 1 {
            assert!(
                !err_nan.contains("failed on another MPI rank"),
                "rank 1 must report its own local lift failure, got: {err_nan}"
            );
        } else {
            assert!(
                err_nan.contains("failed on another MPI rank"),
                "rank {rank} must fail via collective agreement, got: {err_nan}"
            );
        }
        comm.barrier()
            .expect("communicator must stay synchronized after rank-1 NaN lift failure");

        // Fault B: rank 1 passes wrong row count; all other ranks pass valid shape.
        let u_bad_shape = if rank == 1 {
            ComplexMatrix::zeros(n_m.saturating_sub(1).max(1), nbands).unwrap()
        } else {
            ComplexMatrix::zeros(n_m, nbands).unwrap()
        };
        let res_shape = lift_block_mpi(comm, &space, &u_bad_shape);
        let err_shape = res_shape
            .expect_err(
                "lift_block_mpi must fail cleanly on all ranks when rank 1 has shape mismatch",
            )
            .to_string();
        println!(
            "[rank {rank}/{}] lift_block_mpi shape fault -> Err({err_shape})",
            comm.size()
        );
        if rank == 1 {
            assert!(
                !err_shape.contains("failed on another MPI rank"),
                "rank 1 must report its own local shape mismatch, got: {err_shape}"
            );
        } else {
            assert!(
                err_shape.contains("failed on another MPI rank"),
                "rank {rank} must fail via collective agreement, got: {err_shape}"
            );
        }
        comm.barrier()
            .expect("communicator must stay synchronized after rank-1 shape lift failure");
    }

    #[test]
    fn lift_block_mpi_single_rank_failure_agrees_across_all_ranks() {
        dft_mpi::simulate(4, |comm| {
            run_lift_fault_suite(comm);
        });
    }

    #[test]
    #[ignore = "run under real Open MPI with: mpirun -np 4 <bin> --ignored --test-threads=1 real_openmpi_lift_block_mpi_single_rank_failure_exits_cleanly"]
    fn real_openmpi_lift_block_mpi_single_rank_failure_exits_cleanly() {
        let universe = dft_mpi::Universe::init().expect("MPI_Init");
        let world = universe.world();
        run_lift_fault_suite(&world);
    }
}
