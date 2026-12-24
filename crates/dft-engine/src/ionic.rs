//! Shared ionic force/state evaluation seam for native Born-Oppenheimer MD
//! and finite-difference lattice dynamics (phonons).
//!
//! Phase 1 couples strictly to BAANDI's norm-conserving pure plane-wave
//! reference SCF and analytic force path (`refscf::api::solve`), enforcing
//! convergence and verification fail-closed without mutating caller state on
//! failure. Analytic/model potentials implement [`ForceEvaluator`] directly for
//! Level 2-3 VDD verification.

use crate::{
    model::{ScfError, ScfOptions, SpeciesPotential, Verification},
    refscf::{
        api::{self, Derivatives, Request},
        delivered::IonicSeed,
        profile::Profile,
    },
    refstart::StartInput,
};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use std::collections::BTreeMap;
use std::time::Instant;

/// Per-evaluation wall-clock breakdown and work counters (observation only;
/// never feeds back into numerics). Populated by [`NcPurePwEvaluator`] via
/// [`ForceEvaluator::evaluate_with_timings`]; analytic test models leave it `None`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EvaluationTimings {
    /// Total wall seconds inside `ForceEvaluator::evaluate`.
    pub total_s: f64,
    /// Engine startup wall seconds before the first SCF map (`driver::Run::start_s`).
    pub setup_s: f64,
    /// Per-phase startup breakdown (`driver::Run::setup.phases`).
    pub setup_phases_s: BTreeMap<String, f64>,
    /// Sum of `Record::map_s` across all SCF iterations (includes `verification_s`).
    pub scf_maps_s: f64,
    /// Sum of `Record::solve_s` (Davidson solves) across all SCF iterations.
    pub scf_solve_s: f64,
    /// Sum of `Record::density_s` across all SCF iterations.
    pub scf_density_s: f64,
    /// Sum of `Record::potential_s` across all SCF iterations.
    pub scf_potential_s: f64,
    /// Sum of `Record::mixing_s` across all SCF iterations.
    pub scf_mixing_s: f64,
    /// Sum of `Record::energy_s` across all SCF iterations.
    pub scf_energy_s: f64,
    /// Sum of `Record::verification_s` across all SCF iterations.
    pub verification_s: f64,
    /// Total fixed-point verification solve calls (`driver::Run::verification_calls.len()`).
    pub verification_calls: usize,
    /// Total Davidson iterations across ordinary SCF maps.
    pub davidson_iterations: usize,
    /// Total H|psi> columns applied across ordinary SCF maps.
    pub h_columns: usize,
    /// Driver delivery/output wall seconds (`driver::Run::output_s`).
    pub delivery_s: f64,
    /// Derivative preparation (orbital materialization and model check) wall seconds.
    pub prepare_derivatives_s: f64,
    /// Post-SCF analytic force wall seconds (`ForceResult::elapsed`).
    pub forces_s: f64,
    /// Per-stage force breakdown (`ForceResult::timings`).
    pub force_stages_s: BTreeMap<String, f64>,
    /// Continuation seed export wall seconds (`delivered::ionic_seed`), `0.0` if disabled.
    pub seed_export_s: f64,
    /// Conservative named-array payload envelope on rank 0 in bytes.
    pub peak_payload_bytes: Option<usize>,
}

/// Verified energy and Hellmann-Feynman forces at a single ionic configuration.
#[derive(Clone)]
pub struct IonicEvaluation {
    /// Born-Oppenheimer potential energy in Hartree.
    pub potential_energy_ha: f64,
    /// Cartesian atomic forces `-dE/dR_i` in Hartree / Bohr, matching input atom order.
    pub forces_ha_bohr: Vec<[f64; 3]>,
    /// Number of SCF iterations taken for this configuration (0 for analytic models).
    pub scf_iterations: usize,
    /// Whether fixed-point verification passed (or true for exact analytic models).
    pub verified: bool,
    /// Final verification Coulomb error in Hartree, if verification ran.
    pub verification_coulomb_error_ha: Option<f64>,
    /// Final SCF density residual, if applicable.
    pub density_residual: f64,
    /// Optional electronic continuation seed for subsequent ionic steps.
    pub seed: Option<IonicSeed>,
}

/// Pure force/energy oracle contract shared by native MD and FD phonon drivers.
///
/// Implementations must never return unconverged, unverified (unless explicitly
/// opted out), or non-finite energies/forces, and must not corrupt caller state
/// on error.
pub trait ForceEvaluator {
    fn evaluate(
        &mut self,
        cell: &Cell,
        atoms: &[Atom],
        seed: Option<&IonicSeed>,
    ) -> Result<IonicEvaluation, ScfError>;

    /// Evaluate energy and forces plus optional observation-only timings.
    ///
    /// Defaults to calling [`Self::evaluate`] with `None` timings so existing
    /// [`ForceEvaluator`] implementations remain source-compatible.
    fn evaluate_with_timings(
        &mut self,
        cell: &Cell,
        atoms: &[Atom],
        seed: Option<&IonicSeed>,
    ) -> Result<(IonicEvaluation, Option<EvaluationTimings>), ScfError> {
        self.evaluate(cell, atoms, seed).map(|eval| (eval, None))
    }
}

/// Configuration for Phase 1 native coupling to BAANDI's NC pure-PW SCF + forces.
#[derive(Clone, Debug)]
pub struct NcPurePwConfig {
    pub options: ScfOptions,
    pub profile: Profile,
    pub k_points: Vec<KPoint>,
    /// Export an [`IonicSeed`] on each successful evaluation for warm-start reuse.
    pub save_ionic_seed: bool,
}

/// Validate that a configuration stays inside the Phase 1 NC pure-PW contract.
///
/// Fails closed before any SCF on unsupported Phase 2+ combinations (USPP/PAW,
/// PW+AO mixed basis, DFT+U, solvation, embedding, symmetry reduction, dual
/// density grids, or empty k-point sets).
pub fn validate_nc_pure_pw_scope(
    potentials: &[SpeciesPotential<'_>],
    options: &ScfOptions,
    k_points: &[KPoint],
) -> Result<(), ScfError> {
    if k_points.is_empty() {
        return Err(ScfError::InvalidInput(
            "ionic evaluator: at least one k-point is required",
        ));
    }
    if potentials.is_empty() {
        return Err(ScfError::InvalidInput(
            "ionic evaluator: at least one species pseudopotential is required",
        ));
    }
    if crate::refscf::uspp::active(potentials)? {
        return Err(ScfError::InvalidInput(
            "ionic evaluator (Phase 1): USPP/PAW pseudopotentials are out of Phase 1 scope; use norm-conserving pseudopotentials",
        ));
    }
    if options.mixed_basis.is_some() {
        return Err(ScfError::InvalidInput(
            "ionic evaluator (Phase 1): PW+AO mixed basis is out of Phase 1 scope; use pure plane-wave NC DFT",
        ));
    }
    if options.hubbard.is_some() || options.starting_magnetization.is_some() {
        return Err(ScfError::InvalidInput(
            "ionic evaluator (Phase 1): DFT+U and collinear magnetization are out of Phase 1 scope",
        ));
    }
    if options.solvation.is_some() || options.embedding.is_some() {
        return Err(ScfError::InvalidInput(
            "ionic evaluator (Phase 1): solvation and embedding are out of Phase 1 scope",
        ));
    }
    if options.dual_grid_active() {
        return Err(ScfError::InvalidInput(
            "ionic evaluator (Phase 1): dual density grids are out of Phase 1 scope",
        ));
    }
    if options.crystal_density_group {
        return Err(ScfError::InvalidInput(
            "ionic evaluator (Phase 1): crystal symmetry must be off for native MD and finite-difference phonons",
        ));
    }
    if options.standard.is_none() {
        return Err(ScfError::InvalidInput(
            "ionic evaluator (Phase 1): standard reference SCF profile is required",
        ));
    }
    Ok(())
}

/// Real BAANDI norm-conserving pure-PW SCF + analytic force evaluator.
pub struct NcPurePwEvaluator<'a> {
    potentials: &'a [SpeciesPotential<'a>],
    config: NcPurePwConfig,
}

impl<'a> NcPurePwEvaluator<'a> {
    pub fn new(
        potentials: &'a [SpeciesPotential<'a>],
        mut config: NcPurePwConfig,
    ) -> Result<Self, ScfError> {
        config.profile = config.profile.validate()?;
        validate_nc_pure_pw_scope(potentials, &config.options, &config.k_points)?;
        Ok(Self { potentials, config })
    }

    pub fn config(&self) -> &NcPurePwConfig {
        &self.config
    }
}

impl NcPurePwEvaluator<'_> {
    fn evaluate_inner(
        &mut self,
        cell: &Cell,
        atoms: &[Atom],
        seed: Option<&IonicSeed>,
        collect_timings: bool,
    ) -> Result<(IonicEvaluation, Option<EvaluationTimings>), ScfError> {
        if atoms.is_empty() {
            return Err(ScfError::InvalidInput(
                "ionic evaluator: atom list must not be empty",
            ));
        }
        for atom in atoms {
            if atom.fractional_position.iter().any(|x| !x.is_finite()) {
                return Err(ScfError::NonFinite);
            }
        }
        let input = StartInput {
            cell,
            atoms,
            potentials: self.potentials,
            options: &self.config.options,
        };
        let mut request = Request::new(self.config.profile, self.config.k_points.clone());
        request.symmetry = None;
        request.seed = seed.cloned();
        request.save_ionic_seed = self.config.save_ionic_seed;
        request.derivatives = Derivatives {
            forces: true,
            stress: false,
            deferred: false,
            pulay_assessment: Default::default(),
        };

        let eval_clock = collect_timings.then(Instant::now);
        let (delivered, delivery_timings) = if collect_timings {
            let (d, t) = api::solve_with_timings(input, request)?;
            (d, Some(t))
        } else {
            (api::solve(input, request)?, None)
        };
        let run = delivered.run.into_scalar()?;
        let outcome = &run.outcome;
        let result = &outcome.result;
        let scf_iterations = result.history.len();
        let verified = result.verification.as_ref().is_some_and(|v| v.passed());
        let verification_coulomb_error_ha = result
            .verification
            .as_ref()
            .and_then(|v| v.attempts.last())
            .map(|a| a.coulomb_error_ha);
        let density_residual = result
            .history
            .last()
            .map_or(f64::NAN, |h| h.density_residual);

        if !outcome.converged
            || (self.config.options.verification == Verification::FixedPoint && !verified)
        {
            return Err(ScfError::NotConverged {
                history: result.history.clone(),
            });
        }

        let forces = delivered
            .derivatives
            .forces
            .ok_or(ScfError::InvalidInput("ionic evaluator: forces missing"))?;
        if forces.values.len() != atoms.len() {
            return Err(ScfError::InvalidInput(
                "ionic evaluator: force vector length does not match atom count",
            ));
        }
        let potential_energy_ha = result.energy.total_hartree();
        if !potential_energy_ha.is_finite()
            || forces
                .values
                .iter()
                .flatten()
                .any(|component| !component.is_finite())
        {
            return Err(ScfError::NonFinite);
        }

        let timings = if let Some(clock) = eval_clock {
            let delivery_timings = delivery_timings.unwrap_or_default();
            let setup_phases_s: BTreeMap<String, f64> = run
                .setup
                .phases
                .iter()
                .map(|(&k, &v)| (k.to_string(), v))
                .collect();
            let mut scf_maps_s = 0.0;
            let mut scf_solve_s = 0.0;
            let mut scf_density_s = 0.0;
            let mut scf_potential_s = 0.0;
            let mut scf_mixing_s = 0.0;
            let mut scf_energy_s = 0.0;
            let mut verification_s = 0.0;
            let mut davidson_iterations = 0usize;
            let mut h_columns = 0usize;
            for rec in &run.records {
                scf_maps_s += rec.map_s;
                scf_solve_s += rec.solve_s;
                scf_density_s += rec.density_s;
                scf_potential_s += rec.potential_s;
                scf_mixing_s += rec.mixing_s;
                scf_energy_s += rec.energy_s;
                verification_s += rec.verification_s;
                davidson_iterations += rec.davidson_iterations;
                h_columns += rec.h_columns;
            }
            let mut force_stages_s = BTreeMap::new();
            for &(stage, secs) in &forces.timings {
                *force_stages_s.entry(stage.to_string()).or_insert(0.0) += secs;
            }
            Some(EvaluationTimings {
                total_s: clock.elapsed().as_secs_f64(),
                setup_s: run.start_s,
                setup_phases_s,
                scf_maps_s,
                scf_solve_s,
                scf_density_s,
                scf_potential_s,
                scf_mixing_s,
                scf_energy_s,
                verification_s,
                verification_calls: run.verification_calls.len(),
                davidson_iterations,
                h_columns,
                delivery_s: run.output_s,
                prepare_derivatives_s: delivery_timings.prepare_derivatives_s.unwrap_or(0.0),
                forces_s: forces.elapsed.as_secs_f64(),
                force_stages_s,
                seed_export_s: delivery_timings.ionic_seed_s.unwrap_or(0.0),
                peak_payload_bytes: run.peak_payload_bytes_per_rank.first().copied(),
            })
        } else {
            None
        };

        Ok((
            IonicEvaluation {
                potential_energy_ha,
                forces_ha_bohr: forces.values,
                scf_iterations,
                verified,
                verification_coulomb_error_ha,
                density_residual,
                seed: delivered.ionic_seed,
            },
            timings,
        ))
    }
}

impl ForceEvaluator for NcPurePwEvaluator<'_> {
    fn evaluate(
        &mut self,
        cell: &Cell,
        atoms: &[Atom],
        seed: Option<&IonicSeed>,
    ) -> Result<IonicEvaluation, ScfError> {
        self.evaluate_inner(cell, atoms, seed, false)
            .map(|(eval, _)| eval)
    }

    fn evaluate_with_timings(
        &mut self,
        cell: &Cell,
        atoms: &[Atom],
        seed: Option<&IonicSeed>,
    ) -> Result<(IonicEvaluation, Option<EvaluationTimings>), ScfError> {
        self.evaluate_inner(cell, atoms, seed, true)
    }
}

/// Resolve per-atom masses in unified atomic mass units (`u` / amu).
///
/// Resolution order per atom:
/// 1. Explicit species override from `mass_overrides_amu` (keyed by atom species label).
/// 2. Standard IUPAC atomic weight from the matching UPF `element()` symbol
///    (or the atom species label itself if no UPF list is supplied).
///
/// Rejects unknown symbols, zero, negative, or non-finite masses (never silently guesses).
pub fn resolve_atomic_masses_amu(
    atoms: &[Atom],
    potentials: &[SpeciesPotential<'_>],
    mass_overrides_amu: &BTreeMap<String, f64>,
) -> Result<Vec<f64>, ScfError> {
    if atoms.is_empty() {
        return Err(ScfError::InvalidInput(
            "atomic masses: atom list must not be empty",
        ));
    }
    let mut masses = Vec::with_capacity(atoms.len());
    for atom in atoms {
        let mass = if let Some(&override_mass) = mass_overrides_amu.get(&atom.species) {
            override_mass
        } else {
            let symbol = potentials
                .iter()
                .find(|p| p.label == atom.species)
                .map_or(atom.species.as_str(), |p| p.potential.element());
            dft_units::dynamics::standard_atomic_mass_amu(symbol).ok_or(ScfError::InvalidInput(
                "atomic masses: unknown element symbol; supply an explicit positive mass override in amu",
            ))?
        };
        if !mass.is_finite() || mass <= 0.0 {
            return Err(ScfError::InvalidInput(
                "atomic masses: every atomic mass must be finite and strictly positive",
            ));
        }
        masses.push(mass);
    }
    Ok(masses)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::StandardProfile;

    #[test]
    fn scope_guard_rejects_empty_kpoints_and_symmetry() {
        let pp = crate::pool_fixture::potential_with_atomic_start(2.0, 1.0, true, 161, "SLA PZ");
        let species = [SpeciesPotential {
            label: "Si",
            potential: &pp,
        }];
        let mut opts = ScfOptions {
            standard: Some(StandardProfile { threshold_ha: 5e-9 }),
            ..ScfOptions::default()
        };
        assert!(validate_nc_pure_pw_scope(&species, &opts, &[]).is_err());

        let k = [KPoint {
            fractional: [0.0; 3],
            weight: 1.0,
        }];
        assert!(validate_nc_pure_pw_scope(&species, &opts, &k).is_ok());

        opts.crystal_density_group = true;
        assert!(validate_nc_pure_pw_scope(&species, &opts, &k).is_err());
    }

    #[test]
    fn resolve_masses_uses_overrides_and_rejects_invalid() {
        let atoms = [Atom::new("Si", [0.0; 3]), Atom::new("Xx", [0.5; 3])];
        let empty: &[SpeciesPotential<'_>] = &[];
        let mut overrides = BTreeMap::new();
        assert!(resolve_atomic_masses_amu(&atoms, empty, &overrides).is_err());

        overrides.insert("Xx".to_string(), 12.0);
        let masses = resolve_atomic_masses_amu(&atoms, empty, &overrides).unwrap();
        assert_eq!(masses, vec![28.085, 12.0]);

        overrides.insert("Xx".to_string(), -1.0);
        assert!(resolve_atomic_masses_amu(&atoms, empty, &overrides).is_err());
    }
}
