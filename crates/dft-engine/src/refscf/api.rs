//! Reference SCF facade. Adapters own input parsing and output formatting; this
//! module owns dispatch, derivative delivery and fixed-cell continuation.
use super::{delivered, driver, electronic, profile::Profile, symmetry};
use crate::{model::ScfError, model::ScfOutcome, model::ScfResult, refstart::StartInput};
use dft_geometry::kpoints::KPoint;

pub use delivered::IonicSeed;

/// Derivatives are evaluated forces first, then stress. Deferred delivery lets
/// an adapter read SCF diagnostics before stress's cutoff scans consume/reset
/// counters or issue collectives. It must call prepare, forces, then stress at
/// its existing output boundaries. No background work or extra SCF is implied.
#[derive(Default, Clone, Copy)]
pub struct Derivatives {
    pub forces: bool,
    pub stress: bool,
    pub deferred: bool,
    /// Stress only: run the isotropic cutoff-derivative Pulay assessment (three
    /// extra SCFs). Default off (PULAY-OPTIN, 2026-11-26); the tensor is
    /// identical either way.
    pub pulay_assessment: crate::stress::PulayAssessmentMode,
}

pub struct Request {
    pub profile: Profile,
    pub points: Vec<KPoint>,
    pub symmetry: Option<symmetry::Prepared>,
    pub policy: Option<electronic::Policy>,
    /// Fermi-Dirac only: automatic band count up to the policy's band cap.
    /// `None` keeps the fixed count (the cap).
    pub band_growth: Option<electronic::BandGrowth>,
    pub seed: Option<IonicSeed>,
    pub derivatives: Derivatives,
    /// Export the delivered density/orbitals after derivatives for ionic reuse.
    pub save_ionic_seed: bool,
    /// Explicit opt-in pure-PW collinear spin density-residual and verified-step
    /// delivery parity (default `false`; leaves all default/shared paths unchanged).
    ///
    /// When `true`, requires pure-PW (`mixed_basis.is_none()`), norm-conserving
    /// pseudopotentials, `Policy::FixedSpin` or `Policy::SpinFermiDirac`,
    /// `StandardProfile`, `Verification::FixedPoint`, `symmetry = None`, and no
    /// solvation/embedding. Enforces linear spin-channel L2 density convergence
    /// (`sqrt(dv * sum_s ||rho_out^s - rho_in^s||^2)`), occupied/FD residual
    /// polishing, verification HF/band-form/spectrum checks, and delivery of the
    /// freshly verified `Map`.
    pub collinear_density_parity: bool,
}
impl Request {
    pub fn new(profile: Profile, points: Vec<KPoint>) -> Self {
        Self {
            profile,
            points,
            symmetry: None,
            policy: None,
            band_growth: None,
            seed: None,
            derivatives: Derivatives::default(),
            save_ionic_seed: false,
            collinear_density_parity: false,
        }
    }
}

/// Keep each driver's complete records and native result, without converting a
/// spin/FD state to a scalar state or copying numerical arrays.
pub enum Run {
    Scalar(Box<driver::Run>),
    Electronic(Box<electronic::Run>),
}
impl Run {
    pub fn into_scalar(self) -> Result<driver::Run, ScfError> {
        match self {
            Self::Scalar(run) => Ok(*run),
            Self::Electronic(_) => {
                Err(ScfError::InvalidInput("reference API: expected scalar run"))
            }
        }
    }
    pub fn into_electronic(self) -> Result<electronic::Run, ScfError> {
        match self {
            Self::Electronic(run) => Ok(*run),
            Self::Scalar(_) => Err(ScfError::InvalidInput(
                "reference API: expected electronic run",
            )),
        }
    }
}

pub struct Delivered {
    pub run: Run,
    pub derivatives: Observables,
    pub ionic_seed: Option<IonicSeed>,
}

/// Crate-internal timing side-channel for derivative preparation and seed
/// export, keeping [`Delivered`] source-compatible for all external consumers.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct DeliveryTimings {
    /// Wall seconds spent preparing derivatives (orbital materialization and
    /// model checks) when immediate delivery runs; `None` if deferred or skipped.
    pub(crate) prepare_derivatives_s: Option<f64>,
    /// Wall seconds spent exporting the continuation `IonicSeed`; `None` if not saved.
    pub(crate) ionic_seed_s: Option<f64>,
}

/// Optional results plus the checked symmetry retained for deferred delivery.
/// Fields contain results immediately for ordinary solve requests. For deferred
/// requests each evaluator fills its field once; the caller may then take it.
pub struct Observables {
    pub forces: Option<crate::forces::ForceResult>,
    pub stress: Option<crate::stress::StressResult>,
    requested: Derivatives,
    symmetry: Option<symmetry::Prepared>,
    prepared: bool,
    forces_done: bool,
    stress_done: bool,
    /// GD2 (`DERIV_JOINT`): the frozen-Miller stress computed in the joint
    /// pass of the forces, with the identity of the state it belongs to;
    /// consumed by the stress evaluator of the same state.
    joint_stress: Option<(JointKey, crate::stress::StressResult)>,
}

/// Addresses of the borrowed state of a joint derivative pass.
#[derive(Clone, Copy, PartialEq, Eq)]
struct JointKey([usize; 5]);
impl JointKey {
    fn new<T>(input: &StartInput<'_>, electronic: &T) -> Self {
        Self([
            electronic as *const T as usize,
            input.cell as *const _ as usize,
            input.atoms.as_ptr() as usize,
            input.potentials.as_ptr() as usize,
            input.options as *const _ as usize,
        ])
    }
}
impl Observables {
    /// Export continuation at the adapter's delivery boundary, using the same
    /// checked symmetry as derivatives rather than discarding model identity.
    pub fn ionic_seed(
        &self,
        input: StartInput<'_>,
        result: &ScfResult,
    ) -> Result<IonicSeed, ScfError> {
        if let Some(prepared) = &self.symmetry {
            let density: Vec<_> = result.density.iter().copied().collect();
            delivered::ionic_seed_prepared(input, result, &density, prepared)
        } else {
            ionic_seed(input, result)
        }
    }

    pub fn prepare(
        &mut self,
        input: StartInput<'_>,
        outcome: &mut ScfOutcome,
    ) -> Result<(), ScfError> {
        if !self.prepared && (self.requested.forces || self.requested.stress) {
            if let Some(symmetry) = &self.symmetry {
                delivered::force_state_prepared(input, outcome, symmetry)?;
            } else {
                delivered::force_state(input, outcome)?;
            }
            self.prepared = true;
        }
        Ok(())
    }

    /// Spin/FD counterpart of `prepare`: validate the delivered reference
    /// electronic state (model identity, convergence, verification) once.
    pub fn prepare_electronic(
        &mut self,
        input: StartInput<'_>,
        run: &mut electronic::Run,
    ) -> Result<(), ScfError> {
        if !self.prepared && (self.requested.forces || self.requested.stress) {
            let operations = self.symmetry.as_ref().map_or(&[][..], |s| {
                s.operations(input.options.crystal_density_group)
            });
            delivered::prepare_electronic(&input, run, operations)?;
            self.prepared = true;
        }
        Ok(())
    }

    fn state<'a>(
        &'a self,
        input: StartInput<'a>,
        result: &'a ScfResult,
    ) -> Result<crate::ForceState<'a>, ScfError> {
        self.view(input, crate::ElectronicState::Fixed(result))
    }

    fn view<'a>(
        &'a self,
        input: StartInput<'a>,
        electronic: crate::ElectronicState<'a>,
    ) -> Result<crate::ForceState<'a>, ScfError> {
        if !self.prepared {
            return Err(ScfError::InvalidInput(
                "reference API: prepare derivatives first",
            ));
        }
        Ok(crate::ForceState {
            cell: input.cell,
            atoms: input.atoms,
            potentials: input.potentials,
            options: input.options,
            electronic,
            density_floor: None,
            symmetry: self
                .symmetry
                .as_ref()
                .map_or(&[], |s| s.operations(input.options.crystal_density_group)),
        })
    }

    /// The joint-pass stress of the state `key`, if any (always cleared).
    fn take_joint(&mut self, key: JointKey) -> Option<crate::stress::StressResult> {
        self.joint_stress
            .take()
            .and_then(|(k, s)| (k == key).then_some(s))
    }

    pub fn evaluate_forces(
        &mut self,
        input: StartInput<'_>,
        result: &ScfResult,
    ) -> Result<(), ScfError> {
        if self.requested.forces && !self.forces_done {
            let key = JointKey::new(&input, result);
            let state = self.state(input, result)?;
            let (forces, joint) = forces_maybe_joint(&state, self.requested.stress)?;
            self.forces = Some(forces);
            self.joint_stress = joint.map(|s| (key, s));
            self.forces_done = true;
        }
        Ok(())
    }

    /// Forces of a prepared spin/FD delivery: -dF/dR for Fermi-Dirac, -dE/dR
    /// for a fixed spin sector.
    pub fn evaluate_forces_electronic(
        &mut self,
        input: StartInput<'_>,
        run: &electronic::Run,
    ) -> Result<(), ScfError> {
        if self.requested.forces && !self.forces_done {
            let key = JointKey::new(&input, run);
            let state = self.view(input, crate::ElectronicState::Reference(run))?;
            let (forces, joint) = forces_maybe_joint(&state, self.requested.stress)?;
            self.forces = Some(forces);
            self.joint_stress = joint.map(|s| (key, s));
            self.forces_done = true;
        }
        Ok(())
    }

    /// Stress of a prepared spin/FD delivery, after its forces when requested.
    pub fn evaluate_stress_electronic(
        &mut self,
        input: StartInput<'_>,
        run: &electronic::Run,
    ) -> Result<(), ScfError> {
        if self.requested.stress && !self.stress_done {
            if self.requested.forces && !self.forces_done {
                return Err(ScfError::InvalidInput(
                    "reference API: evaluate forces before stress",
                ));
            }
            let key = JointKey::new(&input, run);
            let joint = self.take_joint(key);
            let state = self.view(input, crate::ElectronicState::Reference(run))?;
            self.stress = Some(crate::stress::stress_with_frozen(
                &state,
                self.symmetry.as_ref(),
                self.requested.pulay_assessment,
                joint,
            )?);
            self.stress_done = true;
        }
        Ok(())
    }

    /// Compatibility boundary for ionic adapters whose derivative operations
    /// are selected independently of SCF preparation. The force kernel checks
    /// that these operations match the delivered model; no identity is changed.
    pub fn evaluate_forces_with_operations(
        &mut self,
        input: StartInput<'_>,
        result: &ScfResult,
        operations: &[dft_geometry::symmetry::SymmetryOperation],
    ) -> Result<(), ScfError> {
        if self.requested.forces && !self.forces_done {
            let mut state = self.state(input, result)?;
            state.symmetry = operations;
            self.forces = Some(crate::forces(&state)?);
            self.forces_done = true;
        }
        Ok(())
    }

    /// Select the Pulay assessment of a deferred stress before it is evaluated.
    /// Changing it after the stress was evaluated is an error (the cached
    /// result would not match the request).
    pub fn set_pulay_assessment(
        &mut self,
        mode: crate::stress::PulayAssessmentMode,
    ) -> Result<(), ScfError> {
        if self.stress_done && self.requested.pulay_assessment != mode {
            return Err(ScfError::InvalidInput(
                "reference API: stress already evaluated with another Pulay assessment mode",
            ));
        }
        self.requested.pulay_assessment = mode;
        Ok(())
    }

    pub fn evaluate_stress(
        &mut self,
        input: StartInput<'_>,
        result: &ScfResult,
    ) -> Result<(), ScfError> {
        if self.requested.stress && !self.stress_done {
            if self.requested.forces && !self.forces_done {
                return Err(ScfError::InvalidInput(
                    "reference API: evaluate forces before stress",
                ));
            }
            let key = JointKey::new(&input, result);
            let joint = self.take_joint(key);
            let state = self.state(input, result)?;
            self.stress = Some(crate::stress::stress_with_frozen(
                &state,
                self.symmetry.as_ref(),
                self.requested.pulay_assessment,
                joint,
            )?);
            self.stress_done = true;
        }
        Ok(())
    }
}

/// GD2: forces, and with `stress` requested the frozen-Miller stress of the
/// same state from one joint pass when `DERIV_JOINT` applies. A failing joint
/// pass falls back to the separate force pass (so a stress-only failure
/// still delivers forces, and the stress evaluator reports its own error).
fn forces_maybe_joint(
    state: &crate::ForceState<'_>,
    stress: bool,
) -> Result<
    (
        crate::forces::ForceResult,
        Option<crate::stress::StressResult>,
    ),
    ScfError,
> {
    if stress && let Ok(Some((forces, stress))) = crate::stress::forces_and_frozen_stress(state) {
        return Ok((forces, Some(stress)));
    }
    Ok((crate::forces(state)?, None))
}

/// Same input and request on every rank. Existing drivers select the active
/// communicator; this facade neither changes switches nor adds collectives.
pub fn solve(input: StartInput<'_>, request: Request) -> Result<Delivered, ScfError> {
    stepper(input, request).run_to_end()
}

/// Crate-internal variant of [`solve`] that returns derivative-preparation and
/// seed-export wall seconds alongside [`Delivered`].
pub(crate) fn solve_with_timings(
    input: StartInput<'_>,
    request: Request,
) -> Result<(Delivered, DeliveryTimings), ScfError> {
    let comm = crate::parallel::SharedComm::active();
    super::stepper::Stepper::new(move |boundary| async move {
        solve_continuation_inner(input, request, comm, &boundary, true).await
    })
    .run_to_end()
}

/// Incremental facade with the same dispatch and derivative delivery as solve.
pub fn stepper(input: StartInput<'_>, request: Request) -> super::stepper::Stepper<'_, Delivered> {
    let comm = crate::parallel::SharedComm::active();
    super::stepper::Stepper::new(move |boundary| async move {
        solve_continuation(input, request, comm, &boundary).await
    })
}
async fn solve_continuation(
    input: StartInput<'_>,
    request: Request,
    comm: Option<crate::parallel::SharedComm>,
    boundary: &super::stepper::Boundary,
) -> Result<Delivered, ScfError> {
    solve_continuation_inner(input, request, comm, boundary, false)
        .await
        .map(|(delivered, _)| delivered)
}
async fn solve_continuation_inner(
    input: StartInput<'_>,
    mut request: Request,
    comm: Option<crate::parallel::SharedComm>,
    boundary: &super::stepper::Boundary,
    collect_timings: bool,
) -> Result<(Delivered, DeliveryTimings), ScfError> {
    if input.options.mixed_basis.is_some() {
        crate::mixed_basis::validate_request(&input, &request)?;
    }
    if input.options.hubbard.as_ref().is_some_and(|h| h.active()) {
        if request.save_ionic_seed {
            return Err(ScfError::InvalidInput(
                "active-U relax/ionic continuation remains unqualified (DFTU-2)",
            ));
        }
        if request.derivatives.stress {
            use dft_mpi::Collective;
            let multi_rank = comm.as_ref().is_some_and(|c| c.size() > 1)
                || crate::parallel::SharedComm::active().is_some_and(|c| c.size() > 1);
            if request.derivatives.pulay_assessment != crate::stress::PulayAssessmentMode::Off {
                return Err(ScfError::InvalidInput(
                    "observables.stress: active-U cutoff-scan Pulay assessment remains unqualified; use PulayAssessmentMode::Off",
                ));
            }
            if input.options.verification != crate::Verification::FixedPoint {
                return Err(ScfError::InvalidInput(
                    "observables.stress: active-U stress requires Verification::FixedPoint",
                ));
            }
            if !matches!(request.policy, Some(electronic::Policy::FixedSpin(_))) {
                return Err(ScfError::InvalidInput(
                    "observables.stress: active-U stress requires fixed collinear occupations; finite-temperature and scalar routes remain unqualified",
                ));
            }
            if input.options.mixed_basis.is_some()
                || super::uspp::active(input.potentials)?
                || input.options.solvation.is_some()
                || input.options.embedding.is_some()
                || request.symmetry.is_some()
                || multi_rank
            {
                return Err(ScfError::InvalidInput(
                    "observables.stress: active-U stress requires serial NC fixed-occupation pure PW without symmetry, solvation, embedding or mixed_basis",
                ));
            }
        }
    }

    if input.options.embedding.is_some() && request.symmetry.is_some() {
        return Err(ScfError::InvalidInput(
            "embedding cannot currently be combined with crystal symmetry; set symmetry.mode = \"off\"",
        ));
    }
    if input.options.embedding.is_some() && input.options.solvation.is_some() {
        return Err(ScfError::InvalidInput(
            "embedding cannot currently be combined with implicit solvation or grand-canonical DFT",
        ));
    }
    if request.seed.is_some() && request.policy.is_some() {
        return Err(ScfError::InvalidInput(
            "reference API: ionic seeds with electronic policy are unsupported",
        ));
    }
    if request.policy.is_some() && request.save_ionic_seed {
        return Err(ScfError::InvalidInput(
            "reference API: spin/FD ionic seeds are unsupported",
        ));
    }
    if request.save_ionic_seed && request.derivatives.deferred {
        return Err(ScfError::InvalidInput(
            "reference API: ionic seed export requires immediate delivery",
        ));
    }
    // StartInput contains immutable references; reconstruct it without cloning
    // the model or introducing a new numerical lifetime/ownership convention.
    let model = || StartInput {
        cell: input.cell,
        atoms: input.atoms,
        potentials: input.potentials,
        options: input.options,
    };
    let run = if let Some(comm) = &comm {
        run_request(model(), &mut request, comm, Some(comm.clone()), boundary).await?
    } else {
        run_request(
            model(),
            &mut request,
            &super::metric::Serial,
            None,
            boundary,
        )
        .await?
    };
    let mut output = Delivered {
        run,
        derivatives: Observables {
            forces: None,
            stress: None,
            requested: request.derivatives,
            symmetry: request.symmetry,
            prepared: false,
            forces_done: false,
            joint_stress: None,
            stress_done: false,
        },
        ionic_seed: None,
    };
    let mut timings = DeliveryTimings::default();
    if let Run::Scalar(run) = &mut output.run {
        if !request.derivatives.deferred {
            let prep_clock = collect_timings.then(std::time::Instant::now);
            output.derivatives.prepare(model(), &mut run.outcome)?;
            if let Some(clock) = prep_clock {
                timings.prepare_derivatives_s = Some(clock.elapsed().as_secs_f64());
            }
            output
                .derivatives
                .evaluate_forces(model(), &run.outcome.result)?;
            output
                .derivatives
                .evaluate_stress(model(), &run.outcome.result)?;
        }
        if request.save_ionic_seed {
            let seed_clock = collect_timings.then(std::time::Instant::now);
            let result = &mut run.outcome.result;
            result.materialize_orbitals()?;
            output.ionic_seed = Some(output.derivatives.ionic_seed(model(), result)?);
            if let Some(clock) = seed_clock {
                timings.ionic_seed_s = Some(clock.elapsed().as_secs_f64());
            }
        }
    }
    if let Run::Electronic(run) = &mut output.run
        && !request.derivatives.deferred
    {
        output.derivatives.prepare_electronic(model(), run)?;
        output
            .derivatives
            .evaluate_forces_electronic(model(), run)?;
        output
            .derivatives
            .evaluate_stress_electronic(model(), run)?;
    }
    Ok((output, timings))
}

async fn run_request<K: dft_mpi::Collective>(
    input: StartInput<'_>,
    request: &mut Request,
    comm: &K,
    owned_comm: Option<crate::parallel::SharedComm>,
    boundary: &super::stepper::Boundary,
) -> Result<Run, ScfError> {
    if input.options.mixed_basis.is_some() {
        if request.collinear_density_parity {
            return Err(ScfError::InvalidInput(
                "collinear_density_parity is a pure-PW opt-in and cannot be combined with mixed_basis",
            ));
        }
        return crate::mixed_basis::run_request(input, request, comm, boundary).await;
    }
    let points = request
        .symmetry
        .as_ref()
        .map_or(request.points.as_slice(), |s| s.points());
    if let Some(policy) = request.policy.take() {
        let run = if request.collinear_density_parity {
            electronic::run_continuation_with_collinear_parity(
                input,
                request.profile,
                points,
                policy,
                request.band_growth,
                comm,
                request.symmetry.as_ref(),
                None,
                boundary,
            )
            .await?
        } else {
            electronic::run_continuation(
                input,
                request.profile,
                points,
                policy,
                request.band_growth,
                comm,
                request.symmetry.as_ref(),
                None,
                boundary,
            )
            .await?
        };
        return Ok(Run::Electronic(Box::new(run)));
    }
    if request.collinear_density_parity {
        return Err(ScfError::InvalidInput(
            "collinear_density_parity requires Policy::FixedSpin or Policy::SpinFermiDirac",
        ));
    }
    let run = match request.seed.take() {
        Some(IonicSeed::Gamma(seed)) => {
            if request.symmetry.is_some()
                || points.len() != 1
                || points[0].fractional != [0.; 3]
                || input.options.gamma_real != crate::model::GammaReal::On
            {
                return Err(ScfError::InvalidInput(
                    "reference ionic seed: Gamma/k mismatch",
                ));
            }
            driver::run_seeded_continuation(input, request.profile, comm, *seed, boundary).await?
        }
        Some(IonicSeed::K(seed)) => {
            super::k_driver::run_continuation(
                input,
                request.profile,
                points,
                comm,
                request.symmetry.as_ref(),
                Some(seed),
                boundary,
            )
            .await?
        }
        None if request.symmetry.is_none()
            && points.len() == 1
            && points[0].fractional == [0.; 3]
            && input.options.gamma_real == crate::model::GammaReal::On =>
        {
            dft_geometry::kpoints::validate(points).map_err(super::numerical)?;
            driver::run_inner(input, request.profile, comm, owned_comm, boundary).await?
        }
        None => {
            super::k_driver::run_continuation(
                input,
                request.profile,
                points,
                comm,
                request.symmetry.as_ref(),
                None,
                boundary,
            )
            .await?
        }
    };
    Ok(Run::Scalar(Box::new(run)))
}

/// Export fixed-cell continuation at an adapter's existing delivery boundary.
/// This reads replicated delivered arrays and retains the active communicator.
pub fn ionic_seed(input: StartInput<'_>, result: &ScfResult) -> Result<IonicSeed, ScfError> {
    let density: Vec<_> = result.density.iter().copied().collect();
    if let Some(comm) = crate::parallel::SharedComm::active() {
        delivered::ionic_seed(input, result, &density, &comm)
    } else {
        delivered::ionic_seed(input, result, &density, &super::metric::Serial)
    }
}

#[cfg(test)]
mod seeded_symmetry_tests {
    use super::*;
    use crate::{model::ScfOptions, model::SpeciesPotential};
    use dft_geometry::{Atom, Cell};

    #[test]
    fn prepared_seed_preserves_stepper_delivery() {
        let _scope = dft_numerics::switches::RunConfig::from_pairs(&[])
            .unwrap()
            .enter();
        let cell = Cell::from_user_rows_bohr([[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]]).unwrap();
        let target =
            Cell::from_user_rows_bohr([[5.02, 0., 0.], [0., 5.02, 0.], [0., 0., 5.02]]).unwrap();
        let atoms = [Atom::new("Xx", [0.; 3])];
        let pp = crate::pool_fixture::potential_with_atomic_start(2., 1.8, true, 161, "SLA PZ");
        let potentials = [SpeciesPotential {
            label: "Xx",
            potential: &pp,
        }];
        let points = vec![KPoint {
            fractional: [0.; 3],
            weight: 1.,
        }];
        let mut options = ScfOptions {
            cutoff_hartree: 1.,
            bands: Some(2),
            max_iterations: 100,
            strain_reference: Some(Box::new(cell.clone())),
            ..Default::default()
        };
        let prepared = symmetry::Prepared::new(&cell, &atoms, &points, 1e-7, false).unwrap();
        options.grid_override = Some(
            prepared
                .grid(&StartInput {
                    cell: &cell,
                    atoms: &atoms,
                    potentials: &potentials,
                    options: &options,
                })
                .unwrap(),
        );
        let input = |cell| StartInput {
            cell,
            atoms: &atoms,
            potentials: &potentials,
            options: &options,
        };
        let request = |cell, seed| {
            let mut request = Request::new(Profile::default(), points.clone());
            request.symmetry =
                Some(symmetry::Prepared::new(cell, &atoms, &points, 1e-7, false).unwrap());
            request.seed = seed;
            request.save_ionic_seed = true;
            request.derivatives.forces = true;
            request
        };
        let mut first = solve(input(&cell), request(&cell, None)).unwrap();
        let seed = first
            .ionic_seed
            .take()
            .unwrap()
            .in_cell(&cell, &target, &options)
            .unwrap();
        let a = solve(input(&target), request(&target, Some(seed.clone()))).unwrap();
        let mut stepping = stepper(input(&target), request(&target, Some(seed)));
        stepping.initialize().unwrap();
        let mut steps = 0;
        while !stepping.is_done() {
            stepping.step().unwrap();
            steps += 1;
        }
        assert!(steps > 0);
        let b = stepping.finish().unwrap();
        assert_eq!(
            a.derivatives.forces.as_ref().unwrap().values,
            b.derivatives.forces.as_ref().unwrap().values
        );
        assert!(a.ionic_seed.is_some() && b.ionic_seed.is_some());
        let a = a.run.into_scalar().unwrap();
        let b = b.run.into_scalar().unwrap();
        assert!(a.outcome.converged && b.outcome.converged);
        assert_eq!(
            a.outcome.result.total_hartree().to_bits(),
            b.outcome.result.total_hartree().to_bits()
        );
        assert_eq!(a.outcome.result.density, b.outcome.result.density);
        for (a, b) in a
            .outcome
            .result
            .k_points
            .iter()
            .zip(&b.outcome.result.k_points)
        {
            assert_eq!(
                a.solution.eigenvectors.as_slice(),
                b.solution.eigenvectors.as_slice()
            );
        }
        // The unsymmetrized export must not silently discard this identity.
        assert!(ionic_seed(input(&target), &a.outcome.result).is_err());
        let density: Vec<_> = a.outcome.result.density.iter().copied().collect();
        assert!(
            delivered::ionic_seed_prepared(input(&target), &a.outcome.result, &density, &prepared)
                .is_err()
        );
    }

    /// API-SEED-GRID: a k seed exported by a solve without symmetry lives on
    /// the natural grid; an off-origin atom makes the prepared group carry
    /// fractional translations, so the symmetric grid differs and the seed
    /// must be rejected before any SCF work (never resampled).
    #[test]
    fn unsymmetrized_seed_rejected_on_prepared_grid() {
        let _scope = dft_numerics::switches::RunConfig::from_pairs(&[])
            .unwrap()
            .enter();
        let cell = Cell::from_user_rows_bohr([[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]]).unwrap();
        let atoms = [Atom::new("Xx", [0.125; 3])];
        let pp = crate::pool_fixture::potential_with_atomic_start(2., 1.8, true, 161, "SLA PZ");
        let potentials = [SpeciesPotential {
            label: "Xx",
            potential: &pp,
        }];
        let points = vec![KPoint {
            fractional: [0.; 3],
            weight: 1.,
        }];
        let options = ScfOptions {
            cutoff_hartree: 1.,
            bands: Some(2),
            max_iterations: 100,
            ..Default::default()
        };
        let input = || StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &potentials,
            options: &options,
        };
        let mut plain = Request::new(Profile::default(), points.clone());
        plain.save_ionic_seed = true;
        let plain = solve(input(), plain).unwrap();
        let seed = plain.ionic_seed.unwrap();
        assert!(matches!(seed, IonicSeed::K(_)));
        let natural: [usize; 3] = plain
            .run
            .into_scalar()
            .unwrap()
            .outcome
            .result
            .density
            .shape()
            .try_into()
            .unwrap();
        let prepared = symmetry::Prepared::new(&cell, &atoms, &points, 1e-7, false).unwrap();
        assert!(
            prepared
                .operations(false)
                .iter()
                .any(|o| o.translation.iter().any(|t| *t != 0.))
        );
        assert_ne!(prepared.grid(&input()).unwrap(), natural);
        let mut seeded = Request::new(Profile::default(), points.clone());
        seeded.seed = Some(seed);
        seeded.symmetry = Some(prepared);
        assert!(matches!(
            solve(input(), seeded),
            Err(ScfError::InvalidInput(
                "reference k ionic seed: incompatible cell, basis, grid, mesh or charge"
            ))
        ));
    }

    /// SYM-START-CHECK: on the prepared grid the clipped atomic start of an
    /// off-origin atom (sharp Gaussian atomic charge, rc = 1 Bohr, so the
    /// G-truncated start rings negative and is clipped) has grid components
    /// outside the density sphere; the
    /// from-scratch symmetric solve must start (it was rejected as
    /// "input breaks the selected symmetry"). A genuinely asymmetric start
    /// density (supplied through a seed) is still rejected.
    #[test]
    fn symmetric_start_filters_density_sphere() {
        let _scope = dft_numerics::switches::RunConfig::from_pairs(&[])
            .unwrap()
            .enter();
        let cell = Cell::from_user_rows_bohr([[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]]).unwrap();
        let atoms = [Atom::new("Xx", [0.125; 3])];
        let pp = crate::pool_fixture::potential_with_atomic_start(2., 1.0, true, 161, "SLA PZ");
        let potentials = [SpeciesPotential {
            label: "Xx",
            potential: &pp,
        }];
        let points = vec![KPoint {
            fractional: [0.; 3],
            weight: 1.,
        }];
        let options = ScfOptions {
            cutoff_hartree: 2.,
            bands: Some(2),
            max_iterations: 100,
            ..Default::default()
        };
        let input = || StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &potentials,
            options: &options,
        };
        let request = |seed| {
            let mut request = Request::new(Profile::default(), points.clone());
            request.symmetry =
                Some(symmetry::Prepared::new(&cell, &atoms, &points, 1e-7, false).unwrap());
            request.seed = seed;
            request.save_ionic_seed = true;
            request
        };
        // Before SYM-START-CHECK this solve failed at the start check.
        let mut cold = solve(input(), request(None)).unwrap();
        let seed = cold.ionic_seed.take().unwrap();
        let run = cold.run.into_scalar().unwrap();
        assert!(run.outcome.converged);
        let result = &run.outcome.result;
        // The unmodified symmetric seed is accepted.
        assert!(solve(input(), request(Some(seed.clone()))).is_ok());
        // Break the group by a small, charge-conserving, index-dependent bump.
        let mut density: Vec<f64> = result.density.iter().copied().collect();
        for (i, v) in density.iter_mut().enumerate() {
            *v *= 1. + 1e-3 * ((i * 37) % 11) as f64 / 11.;
        }
        let volume = cell.volume_bohr3();
        let charge = density.iter().sum::<f64>() * volume / density.len() as f64;
        for v in &mut density {
            *v *= result.charge / charge;
        }
        let broken = seed.with_density(&density, volume, result.charge).unwrap();
        assert!(matches!(
            solve(input(), request(Some(broken))),
            Err(ScfError::InvalidInput(
                "symmetry.density: input breaks the selected symmetry; use full mesh"
            ))
        ));
    }

    /// START-COMPLETENESS-227 trace (diagnostic, `#[ignore]`): the cold solve
    /// of `symmetric_start_filters_density_sphere` (one atom, Gamma, standard
    /// profile) with the start switch off and on, at 2, 4 and 6 bands, with
    /// the symmetry on and off. Prints the outcome, exit reason, maps, energy
    /// and eigenvalues, and the last maps' energies of non-converged runs.
    #[test]
    #[ignore = "diagnostic: START-COMPLETENESS-227 trace, run in release with --ignored --nocapture"]
    fn start_random_trace_two_band_symmetric_start() {
        let cell = Cell::from_user_rows_bohr([[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]]).unwrap();
        let atoms = [Atom::new("Xx", [0.125; 3])];
        let pp = crate::pool_fixture::potential_with_atomic_start(2., 1.0, true, 161, "SLA PZ");
        let potentials = [SpeciesPotential {
            label: "Xx",
            potential: &pp,
        }];
        let points = vec![KPoint {
            fractional: [0.; 3],
            weight: 1.,
        }];
        for bands in [2usize, 3, 4] {
            for symmetric in [true, false] {
                for (start, amplitude) in [
                    ("off", "0.05"),
                    ("on", "1e-6"),
                    ("on", "0.05"),
                    ("on", "0.1"),
                ] {
                    let _scope = dft_numerics::switches::RunConfig::from_pairs(&[
                        ("refscf_start_random", start),
                        ("refscf_start_random_amplitude", amplitude),
                    ])
                    .unwrap()
                    .enter();
                    let options = ScfOptions {
                        cutoff_hartree: 2.,
                        bands: Some(bands),
                        max_iterations: 100,
                        ..Default::default()
                    };
                    let mut request = Request::new(Profile::default(), points.clone());
                    if symmetric {
                        request.symmetry = Some(
                            symmetry::Prepared::new(&cell, &atoms, &points, 1e-7, false).unwrap(),
                        );
                    }
                    let input = StartInput {
                        cell: &cell,
                        atoms: &atoms,
                        potentials: &potentials,
                        options: &options,
                    };
                    match solve(input, request).and_then(|s| s.run.into_scalar()) {
                        Ok(run) => {
                            let r = &run.outcome.result;
                            let eps = r.k_points[0]
                                .solution
                                .eigenvalues
                                .iter()
                                .map(|e| format!("{e:.6}"))
                                .collect::<Vec<_>>()
                                .join(" ");
                            let tail: Vec<String> = r
                                .history
                                .iter()
                                .map(|h| {
                                    format!(
                                        "{}:dr {:.2e} eig {:.2e}",
                                        h.iteration, h.density_residual, h.max_eigen_residual
                                    )
                                })
                                .collect();
                            println!(
                                "[trace 2band] bands {bands} symmetry {symmetric} start {start} amplitude {amplitude}: converged {}, maps {}, E {:.12} Ha, exit {}; eps {eps}; history {tail:?}",
                                run.outcome.converged,
                                r.history.len(),
                                r.total_hartree(),
                                run.exit_reason
                            );
                        }
                        Err(e) => println!(
                            "[trace 2band] bands {bands} symmetry {symmetric} start {start} amplitude {amplitude}: ERROR {e}"
                        ),
                    }
                }
            }
        }
    }

    /// START-COMPLETENESS-227 single-factor trace (diagnostic, `#[ignore]`):
    /// the failing arm (2 bands, symmetry on, switch on 0.05) with one factor
    /// changed at a time: the band boundary, the eigensolver tolerance, and
    /// the mixer (history length, beta). The switch-off arm is the control.
    #[test]
    #[ignore = "diagnostic: START-COMPLETENESS-227 trace, run in release with --ignored --nocapture"]
    fn start_random_trace_two_band_single_factor() {
        let cell = Cell::from_user_rows_bohr([[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]]).unwrap();
        let atoms = [Atom::new("Xx", [0.125; 3])];
        let pp = crate::pool_fixture::potential_with_atomic_start(2., 1.0, true, 161, "SLA PZ");
        let potentials = [SpeciesPotential {
            label: "Xx",
            potential: &pp,
        }];
        let points = vec![KPoint {
            fractional: [0.; 3],
            weight: 1.,
        }];
        // (label, switch, bands, tight eigen solves, history, beta, SCF_ETHR_GUARD)
        let arms: [(&str, &str, usize, bool, usize, f64, &str); 12] = [
            ("control: switch off", "off", 2, false, 8, 0.7, "off"),
            ("baseline", "on", 2, false, 8, 0.7, "off"),
            (
                "boundary: 4 bands (whole triplet)",
                "on",
                4,
                false,
                8,
                0.7,
                "off",
            ),
            (
                "boundary: 5 bands (splits the 1.2285 doublet)",
                "on",
                5,
                false,
                8,
                0.7,
                "off",
            ),
            (
                "eigen: options 1e-11, fixed schedule",
                "on",
                2,
                true,
                8,
                0.7,
                "off",
            ),
            (
                "control: switch off, options 1e-11",
                "off",
                2,
                true,
                8,
                0.7,
                "off",
            ),
            ("eigen: SCF_ETHR_GUARD redo", "on", 2, false, 8, 0.7, "redo"),
            ("eigen: SCF_ETHR_GUARD both", "on", 2, false, 8, 0.7, "both"),
            (
                "control: switch off, SCF_ETHR_GUARD both",
                "off",
                2,
                false,
                8,
                0.7,
                "both",
            ),
            ("mixer: history 1", "on", 2, false, 1, 0.7, "off"),
            ("mixer: history 8, beta 0.3", "on", 2, false, 8, 0.3, "off"),
            ("mixer: history 3", "on", 2, false, 3, 0.7, "off"),
        ];
        for (label, start, bands, tight, history, beta, guard) in arms {
            let _scope = dft_numerics::switches::RunConfig::from_pairs(&[
                ("refscf_start_random", start),
                ("refscf_start_random_amplitude", "0.05"),
                ("scf_ethr_guard", guard),
            ])
            .unwrap()
            .enter();
            let mut options = ScfOptions {
                cutoff_hartree: 2.,
                bands: Some(bands),
                max_iterations: 100,
                ..Default::default()
            };
            if tight {
                options.residual_eigen_schedule = false;
                options.initial_eigen_tolerance = 1e-11;
                options.eigen_tolerance = 1e-11;
            }
            let profile = Profile {
                history,
                beta,
                ..Profile::default()
            };
            let mut request = Request::new(profile, points.clone());
            request.symmetry =
                Some(symmetry::Prepared::new(&cell, &atoms, &points, 1e-7, false).unwrap());
            let input = StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &potentials,
                options: &options,
            };
            match solve(input, request).and_then(|s| s.run.into_scalar()) {
                Ok(run) => {
                    let r = &run.outcome.result;
                    let eps = r.k_points[0]
                        .solution
                        .eigenvalues
                        .iter()
                        .map(|e| format!("{e:.6}"))
                        .collect::<Vec<_>>()
                        .join(" ");
                    let tail: Vec<String> = r
                        .history
                        .iter()
                        .map(|h| {
                            format!(
                                "{}:dr {:.2e} eig {:.2e} dav {}",
                                h.iteration,
                                h.density_residual,
                                h.max_eigen_residual,
                                h.davidson_iterations
                            )
                        })
                        .collect();
                    println!(
                        "[trace factor] {label}: converged {}, maps {}, E {:.12} Ha, exit {}; eps {eps}; history {tail:?}",
                        run.outcome.converged,
                        r.history.len(),
                        r.total_hartree(),
                        run.exit_reason
                    );
                }
                Err(e) => println!("[trace factor] {label}: ERROR {e}"),
            }
        }
    }
}
