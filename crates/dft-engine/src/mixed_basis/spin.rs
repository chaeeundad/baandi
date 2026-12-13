//! Constrained-spin (fixed-sector / fixed-moment) PW+AO SCF driver (S1).
//!
//! Uses the existing occupation, spin-XC, mixed eigensolver and density kernels,
//! maintaining separate spin-channel density mixers and non-cancelling channel
//! fixed-point residuals.
use super::*;
use crate::model::SpinSector;
use crate::refscf::stepper::{Boundary, StepKind, StepReport, Visit};
use dft_physics::spin::{SpinFunctional, SpinXc, SpinXcResponse};

// Preserve the qualified spin path's atom order; the production scalar path
// groups species for its distributed setup.
fn per_atom_species<'a>(
    atoms: &'a [Atom],
    positions: &'a [[f64; 3]],
    potentials: &'a [SpeciesPotential<'a>],
) -> Result<Vec<Species<'a>>, ScfError> {
    atoms
        .iter()
        .zip(positions)
        .map(|(a, pos)| {
            let potential = potentials
                .iter()
                .find(|p| p.label == a.species)
                .ok_or(ScfError::InvalidInput("mixed_basis: unknown species"))?
                .potential;
            Ok(Species {
                potential,
                positions_bohr: std::slice::from_ref(pos),
            })
        })
        .collect()
}

type ChannelOccupations = Vec<Vec<Vec<f64>>>;

struct Occupations {
    electrons: f64,
    target: [f64; 2],
    bands: usize,
    theta: Option<f64>,
    sector: SpinSector,
}

impl Occupations {
    fn new(
        policy: &electronic::Policy,
        options: &ScfOptions,
        electrons: f64,
    ) -> Result<Self, ScfError> {
        let (sector, theta, moment, cap) = match policy {
            electronic::Policy::FixedSpin(s) => (s, None, s.moment(), usize::MAX),
            electronic::Policy::SpinFermiDirac {
                sector,
                theta_ha,
                constraint: Constraint::FixedMoment(m),
                band_cap,
            } => {
                crate::model::spin::validate_options(options, *theta_ha, *band_cap)?;
                (sector, Some(*theta_ha), *m, *band_cap)
            }
            _ => {
                return Err(ScfError::InvalidInput(
                    "mixed spin requires fixed sectors or fixed total moment",
                ));
            }
        };
        sector.validate(electrons)?;
        if !moment.is_finite() || moment.abs() > electrons {
            return Err(ScfError::InvalidInput("mixed spin: invalid fixed moment"));
        }
        let target = [(electrons + moment) * 0.5, (electrons - moment) * 0.5];
        let occupied = target[0].max(target[1]).ceil() as usize;
        let default_bands = if theta.is_some() {
            electronic::BandGrowth::automatic_initial(target[0].max(target[1])).min(cap)
        } else {
            occupied.saturating_add(options.extra_bands)
        };
        let bands = options.bands.unwrap_or(default_bands);
        if bands == 0
            || bands > cap
            || bands < occupied
            || (theta.is_some() && bands as f64 <= target[0].max(target[1]))
        {
            return Err(ScfError::InvalidInput(
                "mixed spin: insufficient bands or invalid cap",
            ));
        }
        Ok(Self {
            electrons,
            target,
            bands,
            theta,
            sector: sector.clone(),
        })
    }

    fn evaluate(
        &self,
        packs: &[Vec<KSolvePack>; 2],
        weights: &[f64],
    ) -> Result<(ChannelOccupations, Option<Evaluation>), ScfError> {
        if packs
            .iter()
            .any(|p| p.len() != weights.len() || p.iter().any(|p| p.evals.len() != self.bands))
        {
            return Err(ScfError::InvalidInput(
                "mixed spin occupation shape mismatch",
            ));
        }
        if let Some(theta) = self.theta {
            let energies: Vec<_> = packs
                .iter()
                .flatten()
                .flat_map(|p| p.evals.iter().copied())
                .collect();
            let mut out = vec![0.; energies.len()];
            let eval = FermiDirac::new(theta)
                .evaluate(
                    Layout {
                        capacities: &[1., 1.],
                        weights,
                        bands: self.bands,
                    },
                    &energies,
                    self.electrons,
                    Constraint::FixedMoment(self.target[0] - self.target[1]),
                    &mut out,
                )
                .map_err(|e| ScfError::Numerical(e.to_string()))?;
            let by_spin = out
                .chunks(weights.len() * self.bands)
                .map(|s| s.chunks(self.bands).map(<[f64]>::to_vec).collect())
                .collect();
            Ok((by_spin, Some(eval)))
        } else {
            Ok((
                [self.sector.n_up, self.sector.n_down]
                    .into_iter()
                    .map(|n| {
                        let mut row = vec![0.; self.bands];
                        row[..n].fill(1.);
                        vec![row; weights.len()]
                    })
                    .collect(),
                None,
            ))
        }
    }
}

struct SpinMap {
    packs: [Vec<KSolvePack>; 2],
    occupations: Vec<Vec<Vec<f64>>>,
    fd: Option<Evaluation>,
    density: [Array3<f64>; 2],
    audit: EnergyAudit,
    max_residual: f64,
}

impl SpinMap {
    fn free_energy(&self) -> f64 {
        self.audit.total_hartree() - self.fd.map_or(0., |fd| fd.entropy_term_ha)
    }
}

struct Problem<'a> {
    cell: &'a Cell,
    atoms: &'a [Atom],
    potentials: &'a [SpeciesPotential<'a>],
    options: &'a ScfOptions,
    points: &'a [KPoint],
    bases: Vec<PlaneWaveBasis>,
    grids: Vec<FftGridSpec>,
    hams: [Vec<MixedBasisHamiltonian>; 2],
    k_reports: Vec<MixedBasisKReport>,
    density_grid: FftGridSpec,
    ionic_real: Array3<f64>,
    ionic_g: Array3<Complex64>,
    core: Option<Array3<f64>>,
    ewald: f64,
    occupation: Occupations,
    fft: FftPlan3d,
    xc: SpinXc,
    xc_input: SpinXcResponse,
    xc_output: SpinXcResponse,
    initial: [Array3<f64>; 2],
    density_start_kind: DensityStartKind,
}

impl<'a> Problem<'a> {
    fn new(
        input: StartInput<'a>,
        policy: &electronic::Policy,
        points: &'a [KPoint],
    ) -> Result<Self, ScfError> {
        let o = input.options;
        let cfg = o
            .mixed_basis
            .as_deref()
            .ok_or(ScfError::InvalidInput("mixed basis required"))?;
        cfg.validate(o.cutoff_hartree).map_err(mb_err)?;
        dft_geometry::kpoints::validate(points).map_err(|e| ScfError::Numerical(e.to_string()))?;
        if o.hubbard.is_some()
            || o.solvation.is_some()
            || o.embedding.is_some()
            || o.strain_reference.is_some()
            || o.crystal_density_group
        {
            return Err(ScfError::InvalidInput(
                "mixed spin qualification excludes coupled functionals, strain and symmetry",
            ));
        }
        if o.pw92_prefactor != crate::Pw92Prefactor::Modified
            || o.local_mesh != crate::LocalMesh::Baandi
            || o.radial_even_rule != crate::RadialEvenRule::Simpson3_8
        {
            return Err(ScfError::InvalidInput(
                "mixed spin requires default radial and XC conventions",
            ));
        }
        let functional = match o.functional {
            crate::Functional::LdaPw => SpinFunctional::LdaPw,
            crate::Functional::Pbe => SpinFunctional::Pbe,
            _ => {
                return Err(ScfError::InvalidInput(
                    "mixed spin supports LDA-PW and PBE only",
                ));
            }
        };
        if !o.allow_functional_override
            && input
                .potentials
                .iter()
                .any(|p| !o.functional.matches_upf(p.potential.functional()))
        {
            return Err(ScfError::InvalidInput(
                "pseudopotential functional mismatch",
            ));
        }
        let prepared = build_species_and_positions(input.cell, input.atoms, input.potentials)?;
        let species = per_atom_species(input.atoms, &prepared.positions, input.potentials)?;
        let occupation = Occupations::new(policy, o, prepared.electrons)?;
        let density_basis = PlaneWaveBasis::new(input.cell, Hartree(4. * cfg.ecut_aug_ha))?;
        let density_grid = FftGridSpec::new(&density_basis, &density_basis, o.grid_override)?;
        let dims = density_grid.dims();
        let volume = input.cell.volume_bohr3();
        let mut fft = FftPlan3d::new(dims)?;
        let ionic_g = density_grid.scatter(&ionic_local(&density_basis, volume, &species)?)?;
        let mut ionic_c = Array3::zeros(dims);
        fft.to_real(&ionic_g, &mut ionic_c)?;
        let core =
            density::core_density(&density_basis, &density_grid, volume, &species, &mut fft)?;
        let ewald = ewald::energy(input.cell, &prepared.ions, EwaldOptions::default())?
            .energy
            .0;
        let mut bases = Vec::new();
        let mut grids = Vec::new();
        let mut hams = [Vec::new(), Vec::new()];
        let mut k_reports = Vec::with_capacity(points.len());
        for point in points {
            let pw = PlaneWaveBasis::at_k(input.cell, Hartree(o.cutoff_hartree), point.fractional)?;
            let aug = PlaneWaveBasis::at_k(input.cell, Hartree(cfg.ecut_aug_ha), point.fractional)?;
            let grid = FftGridSpec::new(&aug, &density_basis, Some(dims))?;
            let space = MixedBasisSpace::new(
                input.cell,
                &pw,
                &aug,
                input.atoms,
                &prepared.mb_species,
                cfg,
            )
            .map_err(mb_err)?;
            if occupation.bands > space.n_mixed() {
                return Err(ScfError::InvalidInput(
                    "spin bands exceed retained mixed space",
                ));
            }
            k_reports.push(space.report());
            for channel in &mut hams {
                let nl = NonlocalOperator::new(&aug, volume, &species)?;
                let ham = Hamiltonian::new_with_grid(&aug, grid.clone(), Array3::zeros(dims), nl)?;
                channel.push(
                    MixedBasisHamiltonian::new(ham, space.clone(), cfg.dense_solver_max_dim)
                        .map_err(mb_err)?,
                );
            }
            bases.push(aug);
            grids.push(grid);
        }
        let (initial_total, density_start_kind) = build_initial_density(
            o,
            &density_basis,
            &density_grid,
            volume,
            &species,
            prepared.electrons,
            &mut fft,
        )?;
        let initial = std::array::from_fn(|s| {
            initial_total.mapv(|n| n * occupation.target[s] / prepared.electrons)
        });
        Ok(Self {
            cell: input.cell,
            atoms: input.atoms,
            potentials: input.potentials,
            options: o,
            points,
            bases,
            grids,
            hams,
            k_reports,
            density_grid,
            ionic_real: ionic_c.mapv(|v| v.re),
            ionic_g,
            core,
            ewald,
            occupation,
            fft,
            xc: SpinXc::new(functional, input.cell, dims)?,
            xc_input: SpinXcResponse::new(dims),
            xc_output: SpinXcResponse::new(dims),
            initial,
            density_start_kind,
        })
    }

    fn evaluate(
        &mut self,
        input: &[Array3<f64>; 2],
        eig_tol: f64,
        warm: &[Vec<Option<ComplexMatrix>>; 2],
    ) -> Result<SpinMap, ScfError> {
        let total_in = &input[0] + &input[1];
        let h_in = if dft_physics::xc::screen_negative() {
            hartree::evaluate_signed_compensated(&total_in, self.cell, &mut self.fft)?
        } else {
            hartree::evaluate(&total_in, self.cell, &mut self.fft)?
        };
        self.xc
            .evaluate_with_core(input, self.core.as_ref(), &mut self.xc_input)?;
        let mut packs = [Vec::new(), Vec::new()];
        for s in 0..2 {
            let mut v = self.ionic_real.clone();
            for ((v, h), x) in v
                .iter_mut()
                .zip(&h_in.potential)
                .zip(&self.xc_input.potentials[s])
            {
                *v += h.re + x;
            }
            for h in &mut self.hams[s] {
                h.set_local_potential(v.clone()).map_err(mb_err)?;
            }
            // Keep the test-only spin qualification on its residual-norm solver.
            // The scalar path now uses a different start/convergence policy;
            // adopting that policy for spin needs separate qualification.
            packs[s] = self.hams[s]
                .iter()
                .zip(&warm[s])
                .map(|(ham, previous)| {
                    let solved = ham
                        .solve_eigenpairs(
                            self.occupation.bands,
                            eig_tol,
                            self.options.davidson_max_iterations.max(100),
                            previous.as_ref(),
                        )
                        .map_err(mb_err)?;
                    Ok(KSolvePack {
                        evals: solved.eigenvalues,
                        residuals: solved.residuals,
                        u_mixed: solved.eigenvectors,
                        u_local: None,
                        iters: solved.iterations,
                        h_columns: solved.h_columns,
                        restarts: solved.restarts,
                    })
                })
                .collect::<Result<_, ScfError>>()?;
        }
        let weights: Vec<_> = self.points.iter().map(|p| p.weight).collect();
        let (occupations, fd) = self.occupation.evaluate(&packs, &weights)?;
        let dims = self.density_grid.dims();
        let volume = self.cell.volume_bohr3();
        let dv = volume / dims.iter().product::<usize>() as f64;
        let mut out = std::array::from_fn(|_| Array3::zeros(dims));
        let (mut kinetic_sum, mut nonlocal_sum, mut band_sum, mut eig_bound, mut max_residual) =
            (0., 0., 0., 0., 0_f64);
        for s in 0..2 {
            for (ik, point) in self.points.iter().enumerate() {
                let psi = self.hams[s][ik]
                    .lift_block(&packs[s][ik].u_mixed)
                    .map_err(mb_err)?;
                let cols: Vec<_> = (0..self.occupation.bands)
                    .map(|b| psi.column(b).to_vec())
                    .collect();
                let weighted: Vec<_> = occupations[s][ik]
                    .iter()
                    .map(|f| point.weight * f)
                    .collect();
                out[s] += &density::from_orbitals(
                    &cols,
                    &weighted,
                    &self.grids[ik],
                    volume,
                    &mut self.fft,
                )?;
                kinetic_sum +=
                    point.weight * kinetic::energy(&self.bases[ik], &cols, &occupations[s][ik])?.0;
                let refs: Vec<_> = cols.iter().map(Vec::as_slice).collect();
                let mut nl = vec![0.; self.occupation.bands];
                self.hams[s][ik]
                    .ham_aug()
                    .nonlocal()
                    .expectation_values(&refs, &mut nl)?;
                for (b, nl) in nl.iter().enumerate() {
                    let f = weighted[b];
                    nonlocal_sum += f * nl;
                    band_sum += f * packs[s][ik].evals[b];
                    eig_bound += f * packs[s][ik].residuals[b];
                    if f > 0. || fd.is_some() {
                        max_residual = max_residual.max(packs[s][ik].residuals[b]);
                    }
                }
            }
        }
        let total_out = &out[0] + &out[1];
        let h_out = hartree::evaluate(&total_out, self.cell, &mut self.fft)?;
        self.xc
            .evaluate_with_core(&out, self.core.as_ref(), &mut self.xc_output)?;
        let local = local_energy(&total_out, &self.ionic_g, volume, &mut self.fft)?;
        let mut double_counting = 0.;
        let mut linear_x = 0.;
        for s in 0..2 {
            double_counting += dv
                * out[s]
                    .iter()
                    .zip(&h_in.potential)
                    .zip(&self.xc_input.potentials[s])
                    .map(|((n, h), x)| n * (h.re + x))
                    .sum::<f64>();
            linear_x += dv
                * out[s]
                    .iter()
                    .zip(&input[s])
                    .zip(&self.xc_input.potentials[s])
                    .map(|((o, i), v)| (o - i) * v)
                    .sum::<f64>();
        }
        let linear_h = dv
            * total_out
                .iter()
                .zip(&total_in)
                .zip(&h_in.potential)
                .map(|((o, i), h)| (o - i) * h.re)
                .sum::<f64>();
        let rh = h_out.energy.0 - h_in.energy.0 - linear_h;
        let rx = self.xc_output.energy_ha - self.xc_input.energy_ha - linear_x;
        let audit = EnergyAudit {
            xc_floor: None,
            paw: None,
            hubbard: None,
            solvation: None,
            embedding: None,
            nlcc: self.core.as_ref().map(|c| crate::energy::CoreXcLedger {
                core_electrons: dv * c.sum(),
                core_potential_integral_ha: self.xc_output.core_potential_integral_ha,
                valence_potential_integral_ha: self.xc_output.valence_potential_integral_ha,
            }),
            kinetic: kinetic_sum,
            local,
            local_zero_mode: total_out.sum() * dv * self.ionic_g[[0, 0, 0]].re,
            nonlocal: nonlocal_sum,
            hartree: h_out.energy.0,
            xc: self.xc_output.energy_ha,
            ewald: self.ewald,
            band_sum,
            double_counting,
            band_form: band_sum - double_counting
                + h_out.energy.0
                + self.xc_output.energy_ha
                + self.ewald,
            harris_foulkes: band_sum - h_in.energy.0 + self.xc_input.energy_ha
                - self.xc_input.valence_potential_integral_ha
                + self.ewald,
            functional_difference_bound: rh.abs() + rx.abs() + eig_bound,
        };
        if ![
            audit.total_hartree(),
            audit.band_form,
            audit.harris_foulkes,
            audit.functional_difference_bound,
            max_residual,
        ]
        .iter()
        .all(|x| x.is_finite())
        {
            return Err(ScfError::NonFinite);
        }
        Ok(SpinMap {
            packs,
            occupations,
            fd,
            density: out,
            audit,
            max_residual,
        })
    }
}

fn channel_residual(a: &[Array3<f64>; 2], b: &[Array3<f64>; 2], dv: f64) -> f64 {
    (dv * a
        .iter()
        .zip(b)
        .map(|(a, b)| a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum::<f64>())
        .sum::<f64>())
    .sqrt()
}

struct Delivered {
    map: SpinMap,
    #[cfg_attr(not(test), allow(dead_code))]
    iterations: usize,
    #[cfg_attr(not(test), allow(dead_code))]
    verified: bool,
    #[cfg_attr(not(test), allow(dead_code))]
    spin_residual: f64,
    orbitals: MixedBasisOrbitals,
    history: Vec<electronic::Iteration>,
    verification: VerificationReport,
    verification_calls: Vec<(usize, usize, SolveRecord)>,
}

async fn solve_inner<K: Collective>(
    problem: &mut Problem<'_>,
    comm: &K,
    boundary: Option<&Boundary>,
) -> Result<Delivered, ScfError> {
    if comm.size() != 1 {
        return Err(ScfError::InvalidInput(
            "mixed spin qualification does not support MPI",
        ));
    }
    if let Some(boundary) = boundary {
        boundary
            .ready_state(|visit| match visit {
                Visit::Checkpoint(_) => Err(ScfError::InvalidInput(
                    "mixed_basis collinear spin S1 does not support checkpoint save/resume",
                )),
                Visit::Policy(_) => Err(ScfError::InvalidInput(
                    "mixed_basis collinear spin S1 does not support live policy control",
                )),
            })
            .await;
    }
    let o = problem.options;
    let dv =
        problem.cell.volume_bohr3() / problem.density_grid.dims().iter().product::<usize>() as f64;
    let energy_tol = o
        .energy_tolerance
        .min(o.standard.map_or(o.energy_tolerance, |s| s.threshold_ha));
    let density_tol = o.density_tolerance.min(1e-8);
    let eig_tol = o.eigen_tolerance.min(1e-10);
    if ![energy_tol, density_tol, eig_tol]
        .iter()
        .all(|x| x.is_finite() && *x > 0.)
    {
        return Err(ScfError::InvalidInput(
            "mixed spin: invalid convergence tolerance",
        ));
    }
    let (beta, history_len) = match o.mixing {
        crate::model::Mixing::Linear { beta } => (beta, 1),
        crate::model::Mixing::Pulay { beta, history }
        | crate::model::Mixing::KerkerPulay { beta, history, .. } => (beta, history),
    };
    if !beta.is_finite() || beta <= 0. || beta > 1. {
        return Err(ScfError::InvalidInput(
            "mixed spin: mixing beta must be in (0,1]",
        ));
    }
    if matches!(o.mixing, crate::model::Mixing::KerkerPulay { .. }) {
        return Err(ScfError::InvalidInput(
            "mixed spin qualification does not implement Kerker mixing",
        ));
    }
    let mixer =
        PulayMixer::new(beta, history_len).map_err(|e| ScfError::Numerical(e.to_string()))?;
    let mut mixers = [mixer.clone(), mixer];
    let mut input = problem.initial.clone();
    let mut previous_energy: Option<f64> = None;
    let mut warm = std::array::from_fn(|_| vec![None; problem.points.len()]);
    let mut last = [0.; 8];
    let mut history_rows: Vec<electronic::Iteration> = Vec::new();
    let allow_screened_neg = dft_physics::xc::screen_negative();

    for iteration in 1..=o.max_iterations {
        let map = problem.evaluate(&input, eig_tol, &warm)?;
        for (channel, packs) in warm.iter_mut().zip(&map.packs) {
            for (slot, p) in channel.iter_mut().zip(packs) {
                *slot = Some(p.u_mixed.clone());
            }
        }
        let residual = channel_residual(&map.density, &input, dv);
        let energy_change =
            previous_energy.map_or(f64::INFINITY, |e| (e - map.free_energy()).abs());
        let charges: [f64; 2] = std::array::from_fn(|s| map.density[s].sum() * dv);
        let number_ok = (0..2).all(|s| (charges[s] - problem.occupation.target[s]).abs() <= 1e-10);
        let coverage_ok = map
            .fd
            .is_none_or(|f| f.edge_max_fraction <= 1e-8 && f.edge_electrons <= 1e-10);
        let audit_ok = (map.audit.total_hartree() - map.audit.band_form).abs() <= energy_tol
            && (map.audit.total_hartree() - map.audit.harris_foulkes).abs() <= energy_tol
            && map.audit.functional_difference_bound <= energy_tol;
        last = [
            residual,
            energy_change,
            map.max_residual,
            charges[0],
            charges[1],
            map.audit.total_hartree() - map.audit.band_form,
            map.audit.total_hartree() - map.audit.harris_foulkes,
            map.audit.functional_difference_bound,
        ];
        let total_diff = (&map.density[0] + &map.density[1]) - (&input[0] + &input[1]);
        let dr2_ha =
            hartree::evaluate_signed_compensated(&total_diff, problem.cell, &mut problem.fft)?
                .energy
                .0;
        let dr2_ry = 2.0 * dr2_ha;
        let mut iter_calls = Vec::with_capacity(2 * problem.points.len());
        let mut h_columns_iter = 0usize;
        for (s, packs_s) in map.packs.iter().enumerate() {
            for (ik, pack) in packs_s.iter().enumerate() {
                h_columns_iter += pack.h_columns;
                iter_calls.push((
                    s,
                    ik,
                    build_solve_record(eig_tol, iteration == 1, problem.occupation.bands, pack),
                ));
            }
        }
        let entropy_term_ha = map.fd.map_or(0.0, |fd| fd.entropy_term_ha);
        history_rows.push(electronic::Iteration {
            iteration,
            dr2_ry,
            ethr_ry: 2.0 * eig_tol,
            first_iteration_redo: false,
            energy_ha: map.audit.total_hartree(),
            entropy_term_ha,
            free_energy_ha: map.free_energy(),
            electron_count: charges[0] + charges[1],
            grand_potential_ha: None,
            moment_mu_b: charges[0] - charges[1],
            residual_guard_ha: map.max_residual,
            mixing: BroydenDiagnostics::default(),
            history_conditioning: ConditioningDiagnostics::default(),
            mixing_fraction: beta,
            calls: iter_calls,
        });
        let mut step_report = StepReport::new(
            iteration,
            StepKind::Ordinary,
            dr2_ry,
            map.free_energy(),
            2.0 * eig_tol,
            h_columns_iter,
        );
        step_report.safe_point = true;
        if residual <= density_tol
            && energy_change <= energy_tol
            && map.max_residual <= eig_tol
            && number_ok
            && coverage_ok
            && audit_ok
        {
            let ver_start = Instant::now();
            let ver_tol = eig_tol.min(1e-11);
            let verified = problem.evaluate(&map.density, ver_tol, &warm)?;
            let ver_wall = ver_start.elapsed();
            let spin_residual = channel_residual(&verified.density, &map.density, dv);
            let ver_total_diff =
                (&verified.density[0] + &verified.density[1]) - (&map.density[0] + &map.density[1]);
            let ver_density_res = (dv * ver_total_diff.iter().map(|&d| d * d).sum::<f64>()).sqrt();
            let ver_coulomb = hartree::evaluate_signed_compensated(
                &ver_total_diff,
                problem.cell,
                &mut problem.fft,
            )?
            .energy
            .0;
            let ver_charges: [f64; 2] = std::array::from_fn(|s| verified.density[s].sum() * dv);
            let moment_change =
                ((ver_charges[0] - ver_charges[1]) - (charges[0] - charges[1])).abs();
            let mut max_eig_delta = 0.0_f64;
            let mut ver_dav = 0usize;
            let mut ver_h_cols = 0usize;
            let mut verification_calls = Vec::with_capacity(2 * problem.points.len());
            for s in 0..2 {
                for ik in 0..problem.points.len() {
                    ver_dav += verified.packs[s][ik].iters;
                    ver_h_cols += verified.packs[s][ik].h_columns;
                    verification_calls.push((
                        s,
                        ik,
                        build_solve_record(
                            ver_tol,
                            false,
                            problem.occupation.bands,
                            &verified.packs[s][ik],
                        ),
                    ));
                    for b in 0..problem.occupation.bands {
                        if map.occupations[s][ik][b] > 1e-10 || map.fd.is_some() {
                            max_eig_delta = max_eig_delta.max(
                                (verified.packs[s][ik].evals[b] - map.packs[s][ik].evals[b]).abs(),
                            );
                        }
                    }
                }
            }
            let passed = spin_residual <= density_tol
                && (verified.free_energy() - map.free_energy()).abs() <= energy_tol
                && verified.max_residual <= eig_tol
                && (0..2).all(|s| (ver_charges[s] - problem.occupation.target[s]).abs() <= 1e-10)
                && verified
                    .fd
                    .is_none_or(|f| f.edge_max_fraction <= 1e-8 && f.edge_electrons <= 1e-10)
                && (verified.audit.total_hartree() - verified.audit.band_form).abs() <= energy_tol
                && (verified.audit.total_hartree() - verified.audit.harris_foulkes).abs()
                    <= energy_tol
                && verified.audit.functional_difference_bound <= energy_tol;
            if passed {
                let orbitals = MixedBasisOrbitals::from_collinear(
                    verified.packs[0]
                        .iter()
                        .map(|p| p.u_mixed.clone())
                        .collect(),
                    verified.packs[1]
                        .iter()
                        .map(|p| p.u_mixed.clone())
                        .collect(),
                )?;
                let verification = VerificationReport {
                    attempts: vec![VerificationAttempt {
                        iteration,
                        passed: true,
                        coulomb_error_ha: ver_coulomb,
                        threshold_ha: o.standard.map_or(energy_tol, |s| s.threshold_ha),
                        eigen_tolerance_ha: ver_tol,
                        residual_bound_ha: Some(verified.audit.functional_difference_bound),
                        density_residual: ver_density_res,
                        occupied_eigenvalue_change_ha: max_eig_delta,
                        strict_criteria_met: true,
                        davidson_iterations: ver_dav,
                        operator_applications: ver_h_cols,
                        wall: ver_wall,
                        spin_density_residual: Some(spin_residual),
                        occupation_change_electrons: Some(
                            ((ver_charges[0] - charges[0]).abs())
                                .max((ver_charges[1] - charges[1]).abs()),
                        ),
                        chemical_potential_change_ha: match (verified.fd, map.fd) {
                            (Some(vf), Some(mf)) => Some(
                                vf.roots
                                    .iter()
                                    .zip(mf.roots.iter())
                                    .filter_map(|(&a, &b)| Some((a?.mu_ha - b?.mu_ha).abs()))
                                    .fold(0.0_f64, f64::max),
                            ),
                            _ => None,
                        },
                        moment_change: Some(moment_change),
                    }],
                    schedule: None,
                };
                if let Some(boundary) = boundary {
                    boundary.publish(step_report);
                }
                return Ok(Delivered {
                    map: verified,
                    iterations: iteration,
                    verified: true,
                    spin_residual,
                    orbitals,
                    history: history_rows,
                    verification,
                    verification_calls,
                });
            }
        }
        previous_energy = Some(map.free_energy());
        // Each channel has its own prescribed charge. A concatenated scalar
        // mixer would project the wrong mean and can change the fixed moment.
        for s in 0..2 {
            if problem.occupation.target[s] == 0. {
                input[s].fill(0.);
                continue;
            }
            let before = input[s].as_slice().unwrap();
            let after = map.density[s].as_slice().unwrap();
            let linear = || {
                before
                    .iter()
                    .zip(after)
                    .map(|(i, o)| i + beta * (o - i))
                    .collect::<Vec<_>>()
            };
            let mut next = match o.mixing {
                crate::model::Mixing::Linear { .. } => linear(),
                _ => mixers[s]
                    .mix(
                        before,
                        after,
                        problem.occupation.target[s] / problem.cell.volume_bohr3(),
                    )
                    .unwrap_or_else(|_| {
                        mixers[s].reset();
                        linear()
                    }),
            };
            let bad_pulay = |v: &[f64]| {
                if v.iter().any(|n| !n.is_finite()) {
                    return true;
                }
                if allow_screened_neg {
                    let neg_charge = dv * v.iter().filter(|&&n| n < 0.0).map(|&n| -n).sum::<f64>();
                    neg_charge > 1e-5 * problem.occupation.target[s]
                } else {
                    v.iter().any(|n| *n < 0.0)
                }
            };
            if bad_pulay(&next) {
                mixers[s].reset();
                next = linear();
            }
            let bad_final = |v: &[f64]| {
                if allow_screened_neg {
                    v.iter().any(|n| !n.is_finite())
                } else {
                    v.iter().any(|n| !n.is_finite() || *n < 0.0)
                }
            };
            if bad_final(&next) {
                return Err(ScfError::InvalidInput(
                    "mixed spin mixing produced invalid channel density",
                ));
            }
            input[s].as_slice_mut().unwrap().copy_from_slice(&next);
        }
        if let Some(boundary) = boundary {
            boundary.emit(step_report).await;
        }
    }
    Err(ScfError::Numerical(format!(
        "mixed spin qualification SCF did not converge: residual, dF, eigen, Nup, Ndown, direct-band, direct-HF, bound = {last:?}"
    )))
}

/// Public Γ·NC·collinear constrained-spin PW+AO SCF entry point (S1b).
pub(super) async fn run_request<K: Collective>(
    input: StartInput<'_>,
    request: &mut Request,
    comm: &K,
    boundary: &Boundary,
) -> Result<Run, ScfError> {
    let total_start = Instant::now();
    if comm.size() != 1 {
        return Err(ScfError::InvalidInput(
            "mixed_basis collinear spin S1 does not support MPI",
        ));
    }
    let policy = request
        .policy
        .take()
        .ok_or(ScfError::InvalidInput("mixed spin requires a spin policy"))?;
    let points = request.points.clone();
    let mb_cfg = input
        .options
        .mixed_basis
        .as_deref()
        .ok_or(ScfError::InvalidInput("mixed_basis configuration missing"))?;

    let mut problem = Problem::new(input, &policy, &points)?;
    let setup_s = total_start.elapsed().as_secs_f64();
    let delivered = solve_inner(&mut problem, comm, Some(boundary)).await?;

    let dims = problem.density_grid.dims();
    let dv = problem.cell.volume_bohr3() / dims.iter().product::<usize>() as f64;
    let mb_report = MixedBasisReport::from_k_reports(
        &problem.k_reports,
        problem.options.cutoff_hartree,
        mb_cfg.ecut_aug_ha,
        mb_cfg.enrichment.label(),
    );

    let mut blocks = Vec::with_capacity(2);
    for s in 0..2 {
        let mut ch_blocks = Vec::with_capacity(points.len());
        for (ik, point) in points.iter().enumerate() {
            let psi = problem.hams[s][ik]
                .lift_block(&delivered.map.packs[s][ik].u_mixed)
                .map_err(mb_err)?;
            ch_blocks.push(electronic::BandBlock {
                point: *point,
                eigenvalues_ha: delivered.map.packs[s][ik].evals.clone(),
                occupations: delivered.map.occupations[s][ik].clone(),
                residuals_ha: delivered.map.packs[s][ik].residuals.clone(),
                orbitals: psi,
                lazy: None,
            });
        }
        blocks.push(ch_blocks);
    }

    let n_up = delivered.map.density[0].sum() * dv;
    let n_down = delivered.map.density[1].sum() * dv;
    let moment_mu_b = n_up - n_down;
    let absolute_moment_mu_b = dv
        * delivered.map.density[0]
            .iter()
            .zip(&delivered.map.density[1])
            .map(|(u, d)| (u - d).abs())
            .sum::<f64>();

    let entropy_term_ha = delivered.map.fd.map_or(0.0, |fd| fd.entropy_term_ha);
    let mut thermo = ThermodynamicLedger::new(delivered.map.audit.total_hartree(), entropy_term_ha);
    thermo.chemical_potential_ha = delivered.map.fd.and_then(|fd| fd.roots[0].map(|r| r.mu_ha));
    thermo.electron_count = Some(n_up + n_down);

    let occ_id = match &policy {
        electronic::Policy::FixedSpin(sector) => {
            OccupationIdentity::reference(None, Some(sector), None, None)
        }
        electronic::Policy::SpinFermiDirac {
            sector,
            theta_ha,
            constraint,
            band_cap,
        } => OccupationIdentity::reference(
            Some((*theta_ha, *constraint, *band_cap)),
            Some(sector),
            None,
            None,
        ),
        _ => unreachable!("validated above"),
    };
    let start_report = StartReport {
        density: problem.density_start_kind,
        orbitals: OrbitalStartKind::Kinetic,
    };
    let identity = ModelDescription::new(
        problem.cell,
        problem.atoms,
        problem.potentials,
        problem.options,
        dims,
        points.clone(),
    );
    let mut force_identity = identity.with_policy(occ_id);
    force_identity.reference_delivery = true;

    let mb_result = MixedBasisResult {
        report: mb_report,
        orbitals_mixed: delivered.orbitals,
        used_radial_cache: false,
    };

    let el_run = electronic::Run {
        map_diagnostics: Vec::new(),
        stalls: Vec::new(),
        start_report,
        symmetry: None,
        converged: true,
        density: vec![
            delivered.map.density[0].clone(),
            delivered.map.density[1].clone(),
        ],
        blocks,
        energy: delivered.map.audit,
        thermodynamics: thermo,
        occupations: delivered.map.fd,
        channel_electrons: vec![n_up, n_down],
        moment_mu_b,
        absolute_moment_mu_b,
        history: delivered.history,
        verification: Some(delivered.verification),
        verification_calls: delivered.verification_calls,
        kept_hx: Vec::new(),
        band_growth: None,
        coverage_misses: Vec::new(),
        setup_s,
        total_s: total_start.elapsed().as_secs_f64(),
        policy,
        force_identity,
        hubbard: None,
        mixed_basis: Some(Box::new(mb_result)),
    };
    Ok(Run::Electronic(Box::new(el_run)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool_fixture as common;
    use std::future::Future;
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    fn solve<K: Collective>(mut problem: Problem<'_>, comm: &K) -> Result<Delivered, ScfError> {
        let mut fut = pin!(solve_inner(&mut problem, comm, None));
        let mut cx = Context::from_waker(Waker::noop());
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(res) => res,
            Poll::Pending => unreachable!("solve without boundary never suspends"),
        }
    }

    fn fixture_options() -> ScfOptions {
        ScfOptions {
            cutoff_hartree: 2.,
            bands: Some(4),
            extra_bands: 2,
            mixed_basis: Some(Box::new(dft_physics::mixed_basis::MixedBasisConfig::new(
                3.,
            ))),
            functional: crate::Functional::LdaPw,
            allow_functional_override: true,
            density_tolerance: 1e-8,
            energy_tolerance: 1e-9,
            eigen_tolerance: 1e-9,
            max_iterations: 200,
            start_density: StartDensity::Atomic,
            verification: Verification::FixedPoint,
            ..ScfOptions::default()
        }
    }
    fn sector(up: usize, down: usize) -> SpinSector {
        SpinSector {
            n_up: up,
            n_down: down,
            axis_cartesian: [0., 0., 1.],
            initial_moment_seed: None,
        }
    }

    #[test]
    fn channel_certificate_detects_cancelling_spin_errors() {
        let a = [
            Array3::from_elem([2, 2, 2], 1.),
            Array3::from_elem([2, 2, 2], 1.),
        ];
        let b = [
            Array3::from_elem([2, 2, 2], 1.25),
            Array3::from_elem([2, 2, 2], 0.75),
        ];
        assert_eq!(&a[0] + &a[1], &b[0] + &b[1]);
        assert_eq!(channel_residual(&a, &b, 1.), 1.);
    }

    #[test]
    fn fixed_moment_fd_uses_fractional_constraint_not_integer_initial_sector() {
        let options = fixture_options();
        let policy = electronic::Policy::SpinFermiDirac {
            sector: sector(1, 1),
            theta_ha: 0.02,
            constraint: Constraint::FixedMoment(0.4),
            band_cap: 4,
        };
        let occ = Occupations::new(&policy, &options, 2.).unwrap();
        let packs = std::array::from_fn(|s| {
            vec![KSolvePack {
                evals: vec![-0.4 + s as f64 * 0.02, -0.1, 0.2, 0.5],
                residuals: vec![0.; 4],
                u_mixed: ComplexMatrix::zeros(4, 4).unwrap(),
                u_local: None,
                iters: 0,
                h_columns: 0,
                restarts: 0,
            }]
        });
        let (values, fd) = occ.evaluate(&packs, &[1.]).unwrap();
        assert!((values[0][0].iter().sum::<f64>() - 1.2).abs() < 1e-12);
        assert!((values[1][0].iter().sum::<f64>() - 0.8).abs() < 1e-12);
        assert!(
            values
                .iter()
                .flatten()
                .flatten()
                .all(|f| *f >= 0. && *f <= 1.)
        );
        assert!(fd.unwrap().moment_residual.unwrap().abs() < 1e-12);
        let mut free = policy.clone();
        if let electronic::Policy::SpinFermiDirac { constraint, .. } = &mut free {
            *constraint = Constraint::Total;
        }
        assert!(Occupations::new(&free, &options, 2.).is_err());
    }

    #[test]
    fn fixed_sector_occupations_have_unit_capacity_and_empty_channel() {
        let occ = Occupations::new(
            &electronic::Policy::FixedSpin(sector(2, 0)),
            &fixture_options(),
            2.,
        )
        .unwrap();
        let packs = std::array::from_fn(|_| {
            vec![KSolvePack {
                evals: vec![-1., 0., 1., 2.],
                residuals: vec![0.; 4],
                u_mixed: ComplexMatrix::zeros(4, 4).unwrap(),
                u_local: None,
                iters: 0,
                h_columns: 0,
                restarts: 0,
            }]
        });
        let (values, fd) = occ.evaluate(&packs, &[1.]).unwrap();
        assert_eq!(values[0][0], vec![1., 1., 0., 0.]);
        assert_eq!(values[1][0], vec![0.; 4]);
        assert!(fd.is_none());
    }

    fn run_fixture(policy: electronic::Policy, zero_ao: bool, pbe: bool) -> (Delivered, f64) {
        let cell =
            Cell::from_user_rows_bohr([[7., 0.2, 0.], [0., 7.2, 0.1], [0.1, 0., 7.4]]).unwrap();
        let atoms = vec![
            Atom::new("X", [0.2, 0.3, 0.4]),
            Atom::new("X", [0.55, 0.5, 0.45]),
        ];
        let pp = common::potential_with_atomic_start(
            1.,
            0.8,
            true,
            201,
            if pbe { "PBE" } else { "SLA PW" },
        );
        let species = [SpeciesPotential {
            label: "X",
            potential: &pp,
        }];
        let mut options = fixture_options();
        if pbe {
            options.functional = crate::Functional::Pbe;
        }
        if zero_ao {
            options.mixed_basis.as_mut().unwrap().enrichment =
                dft_physics::mixed_basis::AoEnrichmentMode::ContractedGaussian(Vec::new());
        }
        let points = vec![KPoint {
            fractional: [0.; 3],
            weight: 1.,
        }];
        let config =
            dft_numerics::switches::RunConfig::from_pairs(&[("xc_screen_negative", "off")])
                .unwrap();
        let _scope = config.enter();
        let input = StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &options,
        };
        let problem = Problem::new(input, &policy, &points).unwrap();
        let dims = problem.density_grid.dims();
        let dv = cell.volume_bohr3() / dims.iter().product::<usize>() as f64;
        let delivered = solve(problem, &dft_mpi::Comm::Single).unwrap();
        assert!(delivered.verified);
        assert!(delivered.spin_residual <= 1e-8);
        assert!(delivered.iterations > 0);
        assert!(delivered.orbitals.channel(MixedBasisChannel::Up).is_some());
        assert!(
            delivered
                .orbitals
                .channel(MixedBasisChannel::Down)
                .is_some()
        );
        assert_eq!(delivered.map.occupations.len(), 2);
        eprintln!(
            "spin_qualification zero_ao={zero_ao} pbe={pbe} energy_ha={:.16e} free_energy_ha={:.16e} n_up={:.16e} n_down={:.16e} iterations={} residual={:.3e}",
            delivered.map.audit.total_hartree(),
            delivered.map.free_energy(),
            delivered.map.density[0].sum() * dv,
            delivered.map.density[1].sum() * dv,
            delivered.iterations,
            delivered.spin_residual
        );
        if zero_ao {
            options.mixed_basis = None;
            options.grid_override = Some(dims);
            let mut req = crate::refscf::api::Request::new(
                crate::refscf::profile::Profile {
                    beta: 0.3,
                    history: 6,
                    threshold_ry: 2e-9,
                    preconditioning: crate::refscf::profile::Preconditioning::Plain,
                },
                points,
            );
            req.policy = Some(policy);
            let independent = crate::refscf::api::solve(
                StartInput {
                    cell: &cell,
                    atoms: &atoms,
                    potentials: &species,
                    options: &options,
                },
                req,
            )
            .unwrap();
            let reference = match independent.run {
                Run::Electronic(r) => r,
                _ => panic!("expected electronic reference"),
            };
            assert!(reference.converged);
            assert!(
                (reference.thermodynamics.free_energy_ha - delivered.map.free_energy()).abs()
                    < 1e-8,
                "zero-AO independent PW mismatch: {}",
                reference.thermodynamics.free_energy_ha - delivered.map.free_energy()
            );
        }
        (delivered, dv)
    }

    #[test]
    #[ignore = "release qualification: cargo test --release -p dft-engine --lib mixed_basis::spin -- --include-ignored --nocapture"]
    fn constrained_spin_scf_exchange_and_zero_ao_reference() {
        let (up, dv) = run_fixture(electronic::Policy::FixedSpin(sector(2, 0)), false, false);
        let (down, _) = run_fixture(electronic::Policy::FixedSpin(sector(0, 2)), false, false);
        assert!((up.map.audit.total_hartree() - down.map.audit.total_hartree()).abs() < 1e-10);
        assert!((up.map.density[0].sum() * dv - 2.).abs() < 1e-10);
        assert!(up.map.density[1].sum().abs() < 1e-12);
        assert!(
            channel_residual(
                &up.map.density,
                &[down.map.density[1].clone(), down.map.density[0].clone()],
                dv
            ) < 1e-8
        );
        run_fixture(electronic::Policy::FixedSpin(sector(1, 1)), true, false);
    }

    #[test]
    fn s1_fail_closed_guards_reject_free_moment_mpi_and_couplings() {
        let cell =
            Cell::from_user_rows_bohr([[7., 0.2, 0.], [0., 7.2, 0.1], [0.1, 0., 7.4]]).unwrap();
        let atoms = vec![
            Atom::new("X", [0.2, 0.3, 0.4]),
            Atom::new("X", [0.55, 0.5, 0.45]),
        ];
        let pp = common::potential_with_atomic_start(1., 0.8, true, 201, "SLA PW");
        let species = [SpeciesPotential {
            label: "X",
            potential: &pp,
        }];
        let points = vec![KPoint {
            fractional: [0.; 3],
            weight: 1.,
        }];
        let opts = fixture_options();
        let fixed_policy = electronic::Policy::FixedSpin(sector(1, 1));

        // Free moment (`Constraint::Total`) must be rejected in S1.
        let free_policy = electronic::Policy::SpinFermiDirac {
            sector: sector(1, 1),
            theta_ha: 0.01,
            constraint: Constraint::Total,
            band_cap: 4,
        };
        let err_free = Problem::new(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &species,
                options: &opts,
            },
            &free_policy,
            &points,
        )
        .err()
        .expect("S1 must reject free-moment SpinFermiDirac");
        assert!(err_free.to_string().contains("fixed"));

        // Multi-rank MPI must be rejected in S1.
        let mut bad_strain = opts.clone();
        bad_strain.strain_reference = Some(Box::new(cell.clone()));
        assert!(
            Problem::new(
                StartInput {
                    cell: &cell,
                    atoms: &atoms,
                    potentials: &species,
                    options: &bad_strain,
                },
                &fixed_policy,
                &points,
            )
            .is_err()
        );
        let mut bad_sym = opts.clone();
        bad_sym.crystal_density_group = true;
        assert!(
            Problem::new(
                StartInput {
                    cell: &cell,
                    atoms: &atoms,
                    potentials: &species,
                    options: &bad_sym,
                },
                &fixed_policy,
                &points,
            )
            .is_err()
        );
        dft_mpi::simulate(2, |comm| {
            let p = Problem::new(
                StartInput {
                    cell: &cell,
                    atoms: &atoms,
                    potentials: &species,
                    options: &opts,
                },
                &fixed_policy,
                &points,
            )
            .unwrap();
            let err_mpi = solve(p, comm).err().expect("S1 must reject multi-rank MPI");
            assert!(err_mpi.to_string().contains("MPI"));
        });
    }

    #[test]
    #[ignore = "release qualification: cargo test --release -p dft-engine --lib mixed_basis::spin -- --include-ignored --nocapture"]
    fn fractional_fixed_moment_pbe_fd_scf() {
        let policy = electronic::Policy::SpinFermiDirac {
            sector: sector(1, 1),
            theta_ha: 0.001,
            constraint: Constraint::FixedMoment(0.4),
            band_cap: 4,
        };
        let (run, dv) = run_fixture(policy.clone(), false, true);
        assert!((run.map.density[0].sum() * dv - 1.2).abs() < 1e-10);
        assert!((run.map.density[1].sum() * dv - 0.8).abs() < 1e-10);
        assert!(run.map.fd.unwrap().entropy_term_ha >= 0.);
        // Also cross-check zero-AO fixed-moment FD against independent pure-PW reference.
        let (run_zero, _) = run_fixture(policy, true, true);
        assert!((run_zero.map.density[0].sum() * dv - 1.2).abs() < 1e-10);
        assert!((run_zero.map.density[1].sum() * dv - 0.8).abs() < 1e-10);
    }
}
