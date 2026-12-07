//! Owned-row map for the reference loop. Explicit kernels and call-owned
//! options only: no ScfProblem, session or legacy solver dispatcher.
use super::{
    memory::{Component as Mem, bytes, observe},
    numerical,
};
use crate::{
    Functional, energy::EnergyAudit, model::PhaseTimings, model::ScfError, refstart::StartState,
};
use dft_geometry::Cell;
use dft_mpi::Collective;
use dft_physics::data::{Array3, Complex64 as C};
use dft_solvers::ref_davidson;
use std::{f64::consts::PI, time::Instant};

#[derive(Clone)]
pub(super) struct SolvationFieldSummary {
    pub ledger: crate::energy::SolvationEnergyLedger,
    pub v_solv: Vec<f64>,
    pub v_solv_integral: f64,
}
#[derive(Clone)]
pub(super) struct Fields {
    pub hartree: f64,
    pub xc: f64,
    pub xc_integral: f64,
    pub nlcc: Option<crate::energy::CoreXcLedger>,
    pub solvation: Option<SolvationFieldSummary>,
    pub hxc: Vec<f64>,
    pub vh: Vec<f64>,
}
pub(super) struct Map {
    pub solve: Solution,
    pub warm_start: bool,
    pub density: Vec<f64>,
    pub residuals: Vec<f64>,
    pub energy: EnergyAudit,
    pub timings: PhaseTimings,
    input_fields: Fields,
}
fn sum<K: Collective>(comm: &K, values: &[f64]) -> Result<Vec<f64>, ScfError> {
    let mut out = vec![0.; values.len()];
    comm.tree_sum_f64(values, &mut out).map_err(numerical)?;
    Ok(out)
}
/// Compute the MPI-reduced Track C embedding energy ledger on owned real-space planes.
pub(super) fn embedding_ledger<K: Collective>(
    emb: Option<&crate::refstart::EmbeddingState>,
    comm: &K,
    dv: f64,
    density: &[f64],
) -> Result<Option<dft_physics::embedding::EmbeddingEnergyLedger>, ScfError> {
    let Some(emb) = emb else {
        return Ok(None);
    };
    let el_mm_local = dv
        * density
            .iter()
            .zip(&emb.v_mm_es_planes)
            .map(|(n, v)| n * v)
            .sum::<f64>();
    let pauli_local = emb.v_pauli_planes.as_ref().map_or(0.0, |vp| {
        dv * density.iter().zip(vp).map(|(n, v)| n * v).sum::<f64>()
    });
    let totals = sum(comm, &[el_mm_local, pauli_local])?;
    let el_mm_ha = totals[0];
    let pauli_ha = totals[1];
    let ion_mm_ha = emb.prepared.ion_mm_ha;
    let total_ha = el_mm_ha + ion_mm_ha + pauli_ha;
    if !total_ha.is_finite() {
        return Err(ScfError::NonFinite);
    }
    Ok(Some(dft_physics::embedding::EmbeddingEnergyLedger {
        el_mm_ha,
        ion_mm_ha,
        pauli_ha,
        total_ha,
    }))
}
/// Full-box Hartree and LDA / distributed PBE, in the same convention as refstart.
/// All local errors are agreed before the next transform/collective.
pub(super) fn fields<K: Collective>(
    state: &mut StartState,
    comm: &K,
    cell: &Cell,
    functional: Functional,
    density: &[f64],
) -> Result<Fields, ScfError> {
    let budget = Some(state.electrons);
    fields_with_budget(state, comm, cell, functional, density, budget)
}

/// Same as [`fields`], with an explicit optional total-electron budget for
/// negative-density XC screening (`None` for variable-`N_e` grand-canonical
/// runs so `xc::finish_screening` uses the actual integrated electron count).
pub(super) fn fields_with_budget<K: Collective>(
    state: &mut StartState,
    comm: &K,
    cell: &Cell,
    functional: Functional,
    density: &[f64],
    electron_budget: Option<f64>,
) -> Result<Fields, ScfError> {
    let dims = state.grid.dims();
    let dv = cell.volume_bohr3() / dims.iter().product::<usize>() as f64;
    let screening = dft_physics::xc::screen_negative();
    let total = screening.then(|| {
        density
            .iter()
            .enumerate()
            .map(|(i, n)| n + state.core_density.as_ref().map_or(0., |c| c[i]))
            .collect::<Vec<_>>()
    });
    if let Some(total) = &total {
        crate::refstart::audit_xc_total(
            &state.fields,
            comm,
            total,
            density,
            state.core_density.as_deref(),
            1.0,
            dv,
            "total",
            electron_budget,
            None,
        )?;
    }
    let _scope = screening.then(|| {
        dft_physics::xc::screening_scope(dft_physics::xc::screening_stage(), true, electron_budget)
    });
    let mut coeff = state.fields.forward(comm, density)?;
    // Reuse rho(G) before the Poisson multiplier overwrites it. GGA owns only
    // this rank's slabs/sticks and follows the serial signed-density policy.
    let pbe = if functional == Functional::Pbe {
        Some(if let Some(core) = &mut state.pbe_core {
            core.evaluate(
                state.pw92_prefactor,
                &mut state.fields,
                comm,
                cell,
                density,
                &coeff,
                state.core_density.as_ref().unwrap(),
            )?
        } else {
            dft_physics::gga::distributed::evaluate_pw92(
                state.pw92_prefactor,
                &mut state.fields,
                comm,
                cell,
                density,
                &coeff,
            )?
        })
    } else {
        None
    };
    let solvation_eval = if let Some(solv) = &mut state.solvation {
        let mut tol_cfg = solv.config.solver;
        tol_cfg.tolerance = solv.current_tolerance;
        Some(solv.workspace.evaluate_with_density_g(
            comm,
            density,
            &coeff,
            &solv.ions,
            &solv.config.params,
            &tol_cfg,
        )?)
    } else {
        None
    };
    let b = cell.reciprocal_columns_inverse_bohr();
    for (v, &g) in coeff.iter_mut().zip(state.fields.reciprocal_indices()) {
        let ijk = [g / (dims[1] * dims[2]), g / dims[2] % dims[1], g % dims[2]];
        let m = std::array::from_fn(|a| {
            if ijk[a] <= (dims[a] - 1) / 2 {
                ijk[a] as i32
            } else {
                ijk[a] as i32 - dims[a] as i32
            }
        });
        let g2 = super::density::g_squared(b, m);
        *v = if g == 0 {
            C::default()
        } else {
            *v * (4. * PI / g2)
        };
    }
    let mut hxc = state.fields.inverse(comm, &coeff)?;
    let eh = 0.5 * dv * density.iter().zip(&hxc).map(|(n, v)| n * v).sum::<f64>();
    let xc = if let Some(x) = pbe {
        Ok((x.potential, x.energy, 0.))
    } else if density.is_empty() {
        Ok((Vec::new(), 0., 0.))
    } else {
        let n = Array3::from_shape_vec(
            [density.len(), 1, 1],
            if let Some(total) = &total {
                total.clone()
            } else if let Some(core) = &state.core_density {
                density
                    .iter()
                    .zip(core)
                    .map(|(n, c)| (n + c).abs())
                    .collect()
            } else {
                density.iter().map(|n| n.abs()).collect()
            },
        )
        .map_err(numerical)?;
        let x = match functional {
            Functional::LdaPz => dft_physics::xc::evaluate(&n, dv * n.len() as f64),
            Functional::LdaPw => dft_physics::spin::unpolarized_pw(&n, dv * n.len() as f64),
            Functional::Pbe => {
                return Err(ScfError::InvalidInput(
                    "reference map: PBE must use the distributed GGA evaluator",
                ));
            }
        };
        x.map(|x| {
            (
                x.potential.into_raw_vec_and_offset().0,
                x.energy.0,
                x.potential_integral.0,
            )
        })
    };
    dft_physics::xc::agree_error(comm, xc.as_ref().err().map(ToString::to_string))?;
    let (vxc, ex, _) = xc.map_err(numerical)?;
    // The SCF-cycle note specifies |rho| for LDA evaluation; the signed
    // mixed density itself is never clipped, damped or renormalized.
    let vx = dv * density.iter().zip(&vxc).map(|(n, v)| n * v).sum::<f64>();
    let core_integrals = state.core_density.as_ref().map(|core| {
        [
            dv * core.iter().sum::<f64>(),
            dv * core.iter().zip(&vxc).map(|(c, v)| c * v).sum::<f64>(),
        ]
    });
    let vh = hxc.clone();
    for (h, x) in hxc.iter_mut().zip(vxc) {
        *h += x;
    }
    let solvation = if let Some(eval) = solvation_eval {
        for (h, &vs) in hxc.iter_mut().zip(&eval.v_total_planes) {
            *h += vs;
        }
        let local_vs = dv
            * density
                .iter()
                .zip(&eval.v_total_planes)
                .map(|(n, v)| n * v)
                .sum::<f64>();
        let v_solv_integral = sum(comm, &[local_vs])?[0];
        Some(SolvationFieldSummary {
            ledger: crate::energy::SolvationEnergyLedger {
                electrostatic_ha: eval.electrostatic_ha,
                background_correction_ha: eval.background_correction_ha,
                cavitation_ha: eval.cavitation_ha,
                total_ha: eval.total_ha,
                potential_integral_ha: v_solv_integral,
                iterations: eval.report.iterations,
                relative_residual: eval.report.relative_residual,
                fft_count: eval.report.fft_count,
            },
            v_solv: eval.v_total_planes,
            v_solv_integral,
        })
    } else {
        None
    };
    // GS1D-B: the Hartree part is invariant already; XC on a grid that some
    // operation does not permute is not, so project the sum (ADR 0049).
    if let Some(p) = &mut state.potential_symmetry {
        p.apply(&mut state.fields, comm, &mut hxc)?;
    }
    // Add the core ledger to the existing energy reduction. No extra field
    // transform or collective is needed, and the no-core reduction is unchanged.
    let e = if let Some(v) = core_integrals {
        sum(comm, &[eh, ex, vx, v[0], v[1]])?
    } else {
        sum(comm, &[eh, ex, vx])?
    };
    let nlcc = core_integrals.map(|_| crate::energy::CoreXcLedger {
        core_electrons: e[3],
        core_potential_integral_ha: e[4],
        valence_potential_integral_ha: e[2],
    });
    Ok(Fields {
        nlcc,
        solvation,
        hartree: e[0],
        xc: e[1],
        xc_integral: e[2],
        hxc,
        vh,
    })
}
#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate<K: Collective>(
    state: &mut StartState,
    comm: &K,
    cell: &Cell,
    functional: Functional,
    input: &[f64],
    occupations: &[f64],
    ethr_ry: f64,
    first_step: bool,
    diagnostics: bool,
    cache: &mut Option<(Vec<f64>, Fields)>,
    lean: bool,
    rmm: Option<dft_solvers::ref_rmm::Options>,
    kept: &mut super::kept_hx::KeptHx,
) -> Result<Map, ScfError> {
    let mut timings = PhaseTimings::default();
    let clock = Instant::now();
    let input_fields = cached_fields(state, comm, cell, functional, input, cache)?;
    let potential: Vec<_> = if let Some(emb) = state.embedding.as_deref() {
        state
            .ionic
            .iter()
            .zip(&input_fields.hxc)
            .zip(&emb.v_ext_planes)
            .map(|((i, v), ve)| i + v + ve)
            .collect()
    } else {
        state
            .ionic
            .iter()
            .zip(&input_fields.hxc)
            .map(|(i, v)| i + v)
            .collect()
    };
    let points = state.grid.dims().iter().product::<usize>();
    let v0 = sum(comm, &[potential.iter().sum::<f64>()])?[0] / points as f64;
    let diagonal: Vec<_> = state.diagonal_static.iter().map(|d| d + v0).collect();
    let mut planes = crate::grid_dist::PlaneMap::new(
        state.grid.dims(),
        comm.rank(),
        comm.size(),
        state.fields.first_axis(),
        state.operator.plane_layout().0,
    );
    let mut op_potential = Vec::new();
    planes.a_to_b(comm, &potential, &mut op_potential)?;
    let epoch = state
        .operator
        .owned_epoch()
        .unwrap_or(0)
        .checked_add(1)
        .ok_or(ScfError::InvalidInput("reference potential epoch overflow"))?;
    state
        .operator
        .set_owned_potential(&op_potential, epoch)
        .map_err(numerical)?;
    observe(
        Mem::MapPotential,
        bytes(&potential)
            + bytes(&op_potential)
            + bytes(&diagonal)
            + bytes(&input_fields.hxc)
            + bytes(&input_fields.vh),
    );
    timings.potential = clock.elapsed();
    let clock = Instant::now();
    let mut options = ref_davidson::Options::new(
        occupations.len(),
        ethr_ry / 2.,
        state.electrons as usize / 2,
    );
    options.first_step = first_step;
    options.return_hx = true;
    options.profile = diagnostics;
    if rmm.is_some() {
        kept.invalidate();
    }
    let initial_hx = if rmm.is_none() {
        kept.prepare(comm, &mut state.operator, &state.orbitals, &op_potential)?
    } else {
        None
    };
    let solve = if let Some(mut rmm) = rmm {
        // The RMM preconditioner needs bare t_G, not Davidson's full H diagonal.
        let kinetic: Vec<_> = state
            .operator
            .local_rows()
            .iter()
            .map(|&row| {
                let g = if row == 0 {
                    0
                } else {
                    state.half.plus()[row.div_ceil(2)] as usize
                };
                state.basis.vectors()[g].norm_squared / 2.
            })
            .collect();
        rmm.bands = options.bands;
        rmm.occupied = options.occupied;
        rmm.threshold_ha = options.threshold;
        rmm.profile = options.profile;
        dft_solvers::ref_rmm::solve(comm, &mut state.operator, &state.orbitals, &kinetic, rmm)?
    } else {
        ref_davidson::solve_with_initial_hx(
            comm,
            &mut state.operator,
            &state.orbitals,
            &diagonal,
            options,
            initial_hx.as_ref(),
        )?
    };
    let solve = Solution::from(solve);
    let warm_start = initial_hx.is_some();
    if dft_numerics::switches::on(dft_numerics::switches::Id::REFSCF_MEMORY_TRIM) {
        drop(initial_hx);
        // The solver owns its returned Ritz block. The previous guess is no
        // longer read; retries/verification explicitly install their own guess.
        state.orbitals =
            dft_numerics::RealMatrix::zeros(0, occupations.len()).map_err(numerical)?;
        drop(potential);
        drop(diagonal);
    }
    // An exhausted inner solve must never be silently labelled converged.
    // Re-entry policy belongs to the caller and is recorded as another call.
    timings.diagonalization = clock.elapsed();
    let clock = Instant::now();
    let mut op_density = vec![0.; state.operator.plane_points()];
    kept.density(
        comm,
        &mut state.operator,
        &solve.eigenvectors,
        solve.hx.as_ref().expect("requested HX"),
        &op_potential,
        occupations,
        cell.volume_bohr3(),
        &mut op_density,
    )?;
    if rmm.is_some() {
        kept.invalidate();
    }
    let mut density = Vec::new();
    planes.b_to_a(comm, &op_density, &mut density)?;
    observe(Mem::MapDensity, bytes(&op_density) + bytes(&density));
    if dft_numerics::switches::on(dft_numerics::switches::Id::REFSCF_MEMORY_TRIM) {
        drop(op_density);
        drop(op_potential);
        drop(planes);
    }
    timings.density = clock.elapsed();
    let clock = Instant::now();
    let rows = state.operator.local_rows();
    let hx = solve.hx.as_ref().expect("requested HX");
    let local_r: Vec<_> = solve
        .eigenvalues
        .iter()
        .enumerate()
        .map(|(j, &e)| {
            (0..rows.len())
                .map(|i| (hx[(i, j)] - e * solve.eigenvectors[(i, j)]).powi(2))
                .sum::<f64>()
        })
        .collect();
    let residuals: Vec<_> = sum(comm, &local_r)?.into_iter().map(f64::sqrt).collect();
    let energy = audit(
        state,
        comm,
        cell,
        functional,
        input,
        occupations,
        &solve,
        &density,
        &residuals,
        &input_fields,
        cache,
        !lean,
    )?;
    timings.energy = clock.elapsed();
    if (!lean && !energy.total_hartree().is_finite())
        || !energy.band_sum.is_finite()
        || residuals.iter().any(|r| !r.is_finite())
    {
        return Err(ScfError::NonFinite);
    }
    Ok(Map {
        warm_start,
        solve,
        density,
        residuals,
        energy,
        timings,
        input_fields,
    })
}

/// One-entry cache. Density equality is agreed globally before skipping any
/// collective: local equality alone could deadlock ranks with empty planes.
pub(super) fn cached_fields<K: Collective>(
    state: &mut StartState,
    comm: &K,
    cell: &Cell,
    functional: Functional,
    density: &[f64],
    cache: &mut Option<(Vec<f64>, Fields)>,
) -> Result<Fields, ScfError> {
    let hit = cache.as_ref().is_some_and(|(n, fields)| {
        let density_eq = n.len() == density.len()
            && n.iter()
                .zip(density)
                .all(|(a, b)| a.to_bits() == b.to_bits());
        let solv_tol_ok = state.solvation.as_ref().is_none_or(|solv| {
            fields
                .solvation
                .as_ref()
                .is_some_and(|s| s.ledger.relative_residual <= solv.current_tolerance)
        });
        density_eq && solv_tol_ok
    });
    if sum(comm, &[f64::from(!hit)])?[0] == 0. {
        return Ok(cache.as_ref().expect("global cache hit").1.clone());
    }
    let value = fields(state, comm, cell, functional, density)?;
    *cache = Some((density.to_vec(), value.clone()));
    let (n, v) = cache.as_ref().expect("installed fields");
    observe(
        Mem::FieldCache,
        bytes(n)
            + bytes(&v.hxc)
            + bytes(&v.vh)
            + v.solvation.as_ref().map_or(0, |s| bytes(&s.v_solv)),
    );
    Ok(value)
}

#[allow(clippy::too_many_arguments)]
fn audit<K: Collective>(
    state: &mut StartState,
    comm: &K,
    cell: &Cell,
    functional: Functional,
    input: &[f64],
    occupations: &[f64],
    solve: &Solution,
    density: &[f64],
    residuals: &[f64],
    input_fields: &Fields,
    cache: &mut Option<(Vec<f64>, Fields)>,
    full: bool,
) -> Result<EnergyAudit, ScfError> {
    let rows = state.operator.local_rows();
    let points = state.grid.dims().iter().product::<usize>();
    if !full {
        // NaN is an unavailable audit slot, never a convergence input. The
        // existing JSON float serializer writes it as null. Delivery fills all
        // slots before exposing a ScfResult.
        let dv = cell.volume_bohr3() / points as f64;
        let dc = sum(
            comm,
            &[dv * density
                .iter()
                .zip(&input_fields.hxc)
                .map(|(n, v)| n * v)
                .sum::<f64>()],
        )?[0];
        let band_sum = solve
            .eigenvalues
            .iter()
            .zip(occupations)
            .map(|(e, f)| e * f)
            .sum();
        let ewald = state.ewald.energy.0;
        let mut harris_foulkes =
            band_sum - input_fields.hartree + input_fields.xc - input_fields.xc_integral + ewald;
        if let Some(s) = &input_fields.solvation {
            harris_foulkes += s.ledger.total_ha - s.v_solv_integral;
        }
        if let Some(emb) = state.embedding.as_deref() {
            harris_foulkes += emb.prepared.ion_mm_ha;
        }
        return Ok(EnergyAudit {
            xc_floor: None,
            hubbard: None,
            paw: None,
            nlcc: None,
            solvation: None,
            embedding: None,
            kinetic: f64::NAN,
            local: f64::NAN,
            nonlocal: f64::NAN,
            local_zero_mode: f64::NAN,
            hartree: f64::NAN,
            xc: f64::NAN,
            ewald,
            band_sum,
            double_counting: dc,
            band_form: f64::NAN,
            harris_foulkes,
            functional_difference_bound: f64::NAN,
        });
    }
    let mut kinetic = 0.;
    for (j, &f) in occupations.iter().enumerate() {
        for (i, &row) in rows.iter().enumerate() {
            let g = if row == 0 {
                0
            } else {
                state.half.plus()[row.div_ceil(2)] as usize
            };
            kinetic +=
                f * solve.eigenvectors[(i, j)].powi(2) * state.basis.vectors()[g].norm_squared / 2.;
        }
    }
    let mut nl = vec![0.; occupations.len()];
    state
        .operator
        .nonlocal_band_energies(comm, &solve.eigenvectors, &mut nl)
        .map_err(numerical)?;
    let nonlocal = nl.iter().zip(occupations).map(|(v, f)| v * f).sum();

    let dv = cell.volume_bohr3() / points as f64;
    let integrals = sum(
        comm,
        &[
            kinetic,
            dv * density
                .iter()
                .zip(&state.ionic)
                .map(|(n, v)| n * v)
                .sum::<f64>(),
            dv * density
                .iter()
                .zip(&input_fields.hxc)
                .map(|(n, v)| n * v)
                .sum::<f64>(),
            state.ionic.iter().sum::<f64>() / points as f64,
            dv * density
                .iter()
                .zip(input)
                .zip(&input_fields.hxc)
                .map(|((o, i), v)| (o - i) * v)
                .sum::<f64>(),
            dv * density
                .iter()
                .zip(input)
                .zip(&input_fields.vh)
                .map(|((o, i), v)| (o - i) * v)
                .sum::<f64>(),
        ],
    )?;
    let output_fields = cached_fields(state, comm, cell, functional, density, cache)?;
    let embedding = embedding_ledger(state.embedding.as_deref(), comm, dv, density)?;
    let band_sum: f64 = solve
        .eigenvalues
        .iter()
        .zip(occupations)
        .map(|(e, f)| e * f)
        .sum();
    let ewald = state.ewald.energy.0;
    let mut band_form = band_sum - integrals[2] + output_fields.hartree + output_fields.xc + ewald;
    if let Some(s) = &output_fields.solvation {
        band_form += s.ledger.total_ha;
    }
    if let Some(e) = &embedding {
        band_form += e.ion_mm_ha;
    }
    let mut harris_foulkes =
        band_sum - input_fields.hartree + input_fields.xc - input_fields.xc_integral + ewald;
    if let Some(s) = &input_fields.solvation {
        harris_foulkes += s.ledger.total_ha - s.v_solv_integral;
    }
    if let Some(e) = &embedding {
        harris_foulkes += e.ion_mm_ha;
    }
    let eig_bound: f64 = residuals.iter().zip(occupations).map(|(r, f)| r * f).sum();
    let functional_difference_bound = if let (Some(in_s), Some(out_s)) =
        (&input_fields.solvation, &output_fields.solvation)
    {
        let l_solv = sum(
            comm,
            &[dv * density
                .iter()
                .zip(input)
                .zip(&in_s.v_solv)
                .map(|((o, i), v)| (o - i) * v)
                .sum::<f64>()],
        )?[0];
        (output_fields.hartree - input_fields.hartree - integrals[5]).abs()
            + (output_fields.xc - input_fields.xc - (integrals[4] - integrals[5] - l_solv)).abs()
            + (out_s.ledger.total_ha - in_s.ledger.total_ha - l_solv).abs()
            + eig_bound
    } else {
        (output_fields.hartree - input_fields.hartree - integrals[5]).abs()
            + (output_fields.xc - input_fields.xc - (integrals[4] - integrals[5])).abs()
            + eig_bound
    };
    let energy = EnergyAudit {
        xc_floor: None,
        hubbard: None,
        paw: None,
        nlcc: output_fields.nlcc.clone(),
        solvation: output_fields.solvation.as_ref().map(|s| s.ledger.clone()),
        embedding,
        kinetic: integrals[0],
        local: integrals[1],
        nonlocal,
        local_zero_mode: state.electrons * integrals[3],
        hartree: output_fields.hartree,
        xc: output_fields.xc,
        ewald,
        band_sum,
        double_counting: integrals[2],
        band_form,
        harris_foulkes,
        functional_difference_bound,
    };
    Ok(energy)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn complete_audit<K: Collective>(
    step: &mut Map,
    state: &mut StartState,
    comm: &K,
    cell: &Cell,
    functional: Functional,
    input: &[f64],
    occupations: &[f64],
    cache: &mut Option<(Vec<f64>, Fields)>,
) -> Result<(), ScfError> {
    if step.energy.kinetic.is_nan() {
        step.energy = audit(
            state,
            comm,
            cell,
            functional,
            input,
            occupations,
            &step.solve,
            &step.density,
            &step.residuals,
            &step.input_fields,
            cache,
            true,
        )?;
        if !step.energy.total_hartree().is_finite() {
            return Err(ScfError::NonFinite);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cached_fields_equal_fresh_bits_and_agree_on_local_misses() {
        dft_mpi::simulate(3, |comm| {
            let pp = crate::pool_fixture::potential_with_atomic_start(2., 1.8, true, 161, "SLA PZ");
            let cell =
                Cell::from_user_rows_bohr([[7., 0., 0.], [0.2, 7., 0.], [0., 0.1, 7.]]).unwrap();
            let atoms = [dft_geometry::Atom::new("Xx", [0.13, 0.21, 0.32])];
            let potentials = [crate::model::SpeciesPotential {
                label: "Xx",
                potential: &pp,
            }];
            let options = crate::model::ScfOptions {
                gamma_real: crate::model::GammaReal::On,
                cutoff_hartree: 1.,
                bands: Some(3),
                ..Default::default()
            };
            let mut state = crate::refstart::start(
                crate::refstart::StartInput {
                    cell: &cell,
                    atoms: &atoms,
                    potentials: &potentials,
                    options: &options,
                },
                comm,
            )
            .unwrap();
            let mut density = state.density.clone();
            let mut cache = None;
            for change in [false, false, true, false] {
                if change && comm.rank() == 0 {
                    density[0] += 1e-8;
                }
                let cached = cached_fields(
                    &mut state,
                    comm,
                    &cell,
                    Functional::LdaPz,
                    &density,
                    &mut cache,
                )
                .unwrap();
                let fresh = fields(&mut state, comm, &cell, Functional::LdaPz, &density).unwrap();
                assert_eq!(cached.hartree.to_bits(), fresh.hartree.to_bits());
                assert_eq!(cached.xc.to_bits(), fresh.xc.to_bits());
                assert_eq!(cached.xc_integral.to_bits(), fresh.xc_integral.to_bits());
                assert_eq!(cached.hxc, fresh.hxc);
                assert_eq!(cached.vh, fresh.vh);
            }
        });
    }
    #[test]
    fn nlcc_fields_use_total_xc_but_valence_hartree_and_integrals() {
        for ranks in [1, 3, 8] {
            dft_mpi::simulate(ranks, |comm| {
                let pp =
                    crate::pool_fixture::potential_with_atomic_start(2., 1.8, false, 161, "SLA PZ");
                let cell =
                    Cell::from_user_rows_bohr([[7., 0., 0.], [0., 7., 0.], [0., 0., 7.]]).unwrap();
                let atoms = [dft_geometry::Atom::new("Xx", [0.13, 0.21, 0.32])];
                let potentials = [crate::model::SpeciesPotential {
                    label: "Xx",
                    potential: &pp,
                }];
                let options = crate::model::ScfOptions {
                    gamma_real: crate::model::GammaReal::On,
                    cutoff_hartree: 1.,
                    bands: Some(3),
                    ..Default::default()
                };
                let mut state = crate::refstart::start(
                    crate::refstart::StartInput {
                        cell: &cell,
                        atoms: &atoms,
                        potentials: &potentials,
                        options: &options,
                    },
                    comm,
                )
                .unwrap();
                let mut density = state.density.clone();
                // Exercise signed mixed input without putting core into Hartree.
                if let Some(n) = density.first_mut() {
                    *n = -1e-5;
                }
                let dv = cell.volume_bohr3() / state.grid.dims().iter().product::<usize>() as f64;
                for functional in [Functional::LdaPz, Functional::LdaPw] {
                    state.core_density = None;
                    let bare = fields(&mut state, comm, &cell, functional, &density).unwrap();
                    state.core_density = Some(vec![0.02; density.len()]);
                    let with_core = fields(&mut state, comm, &cell, functional, &density).unwrap();
                    assert_eq!(bare.hartree.to_bits(), with_core.hartree.to_bits());
                    assert_eq!(bare.vh, with_core.vh);
                    let total = Array3::from_shape_vec(
                        [density.len(), 1, 1],
                        density.iter().map(|n| (n + 0.02).abs()).collect(),
                    )
                    .unwrap();
                    let mut local = [0.; 3];
                    if !density.is_empty() {
                        let x = match functional {
                            Functional::LdaPz => {
                                dft_physics::xc::evaluate(&total, dv * total.len() as f64)
                            }
                            Functional::LdaPw => {
                                dft_physics::spin::unpolarized_pw(&total, dv * total.len() as f64)
                            }
                            Functional::Pbe => unreachable!(),
                        }
                        .unwrap();
                        local = [
                            x.energy.0,
                            dv * density
                                .iter()
                                .zip(&x.potential)
                                .map(|(n, v)| n * v)
                                .sum::<f64>(),
                            dv * 0.02 * x.potential.iter().sum::<f64>(),
                        ];
                        for ((v, h), x) in with_core.hxc.iter().zip(&bare.vh).zip(&x.potential) {
                            assert_eq!(v.to_bits(), (h + x).to_bits());
                        }
                    }
                    let expected = sum(comm, &local).unwrap();
                    let ledger = with_core.nlcc.unwrap();
                    assert!((with_core.xc - expected[0]).abs() < 1e-13);
                    assert!((with_core.xc_integral - expected[1]).abs() < 1e-13);
                    assert!((ledger.valence_potential_integral_ha - expected[1]).abs() < 1e-13);
                    assert!((ledger.core_potential_integral_ha - expected[2]).abs() < 1e-13);
                    assert!((ledger.core_electrons - 0.02 * cell.volume_bohr3()).abs() < 1e-12);
                }
            });
        }
    }
}

// Solver accounting is consumed by solve_map before a Map can be pending.
// Retained maps need numerical output only; no solver is replayed on restore.
pub(super) struct Solution {
    pub eigenvalues: Vec<f64>,
    pub eigenvectors: dft_numerics::RealMatrix,
    pub hx: Option<dft_numerics::RealMatrix>,
    pub converged: Vec<bool>,
    pub ritz_changes_ha: Vec<Vec<f64>>,
    pub ritz_values_ha: Vec<Vec<[f64; 2]>>,
    pub band_thresholds_ha: Vec<f64>,
    pub record: Option<ref_davidson::Record>,
}
impl From<ref_davidson::Solution> for Solution {
    fn from(s: ref_davidson::Solution) -> Self {
        Self {
            eigenvalues: s.eigenvalues,
            eigenvectors: s.eigenvectors,
            hx: s.hx,
            converged: s.converged,
            ritz_changes_ha: s.ritz_changes_ha,
            ritz_values_ha: s.ritz_values_ha,
            band_thresholds_ha: s.band_thresholds_ha,
            record: Some(s.record),
        }
    }
}
impl super::checkpoint::Codec for Solution {
    fn put(&self, o: &mut Vec<u8>) -> Result<(), ScfError> {
        super::checkpoint::Codec::put(&self.eigenvalues, o)?;
        super::checkpoint::Codec::put(&self.eigenvectors, o)?;
        super::checkpoint::Codec::put(&self.hx, o)?;
        super::checkpoint::Codec::put(&self.converged, o)?;
        super::checkpoint::Codec::put(&self.ritz_changes_ha, o)?;
        super::checkpoint::Codec::put(&self.ritz_values_ha, o)?;
        super::checkpoint::Codec::put(&self.band_thresholds_ha, o)?;
        Ok(())
    }
    fn get(r: &mut super::checkpoint::Reader<'_>) -> Result<Self, ScfError> {
        Ok(Self {
            eigenvalues: super::checkpoint::Codec::get(r)?,
            eigenvectors: super::checkpoint::Codec::get(r)?,
            hx: super::checkpoint::Codec::get(r)?,
            converged: super::checkpoint::Codec::get(r)?,
            ritz_changes_ha: super::checkpoint::Codec::get(r)?,
            ritz_values_ha: super::checkpoint::Codec::get(r)?,
            band_thresholds_ha: super::checkpoint::Codec::get(r)?,
            record: None,
        })
    }
}
super::checkpoint::record!(SolvationFieldSummary {
    ledger,
    v_solv,
    v_solv_integral
});
super::checkpoint::record!(Fields {
    hartree,
    xc,
    xc_integral,
    nlcc,
    solvation,
    hxc,
    vh
});
super::checkpoint::record!(Map {
    solve,
    warm_start,
    density,
    residuals,
    energy,
    timings,
    input_fields
});

impl Fields {
    pub(super) fn validate_checkpoint(&self, planes: usize) -> Result<(), ScfError> {
        if self.hxc.len() != planes
            || self.vh.len() != planes
            || self.hxc.iter().chain(&self.vh).any(|v| !v.is_finite())
            || !self.hartree.is_finite()
            || !self.xc.is_finite()
            || !self.xc_integral.is_finite()
            || self.solvation.as_ref().is_some_and(|s| {
                s.v_solv.len() != planes
                    || s.v_solv.iter().any(|v| !v.is_finite())
                    || !s.v_solv_integral.is_finite()
                    || !s.ledger.total_ha.is_finite()
            })
        {
            return Err(super::checkpoint::invalid("cached field shape/values"));
        }
        Ok(())
    }
}
impl Map {
    pub(super) fn validate_checkpoint(
        &self,
        rows: usize,
        bands: usize,
        planes: usize,
    ) -> Result<(), ScfError> {
        self.input_fields.validate_checkpoint(planes)?;
        let x = &self.solve.eigenvectors;
        if self.density.len() != planes
            || self.residuals.len() != bands
            || self.solve.eigenvalues.len() != bands
            || self.solve.converged.len() != bands
            || x.rows() != rows
            || x.cols() != bands
            || x.as_slice()
                .iter()
                .chain(&self.density)
                .chain(&self.residuals)
                .chain(&self.solve.eigenvalues)
                .any(|v| !v.is_finite())
            || self.solve.hx.as_ref().is_some_and(|h| {
                h.rows() != rows || h.cols() != bands || h.as_slice().iter().any(|v| !v.is_finite())
            })
        {
            return Err(super::checkpoint::invalid("pending Gamma map shape/values"));
        }
        Ok(())
    }
}
