//! Sequential-k maps sharing the real driver's density functional and mixing.
use super::{
    map::{self, Fields},
    numerical,
};
use crate::{
    Functional,
    energy::EnergyAudit,
    model::PhaseTimings,
    model::ScfError,
    refstart::{KOrbitals, KStartState},
};
use dft_geometry::Cell;
use dft_mpi::Collective;
use dft_solvers::{ref_davidson, ref_davidson_complex};
use std::sync::Arc;
use std::time::Instant;
pub(super) struct PerK {
    pub eigenvalues: Vec<f64>,
    pub residuals: Vec<f64>,
    pub converged: Vec<bool>,
    pub calls: Vec<super::record::SolveRecord>,
}
/// One k point's map output as the k-order replay consumes it (and as GK9
/// pools exchange it): the solve record, the per-band kinetic terms and the
/// nonlocal term (non-lean maps), the squared residual norms (GK4 deferred
/// maps) and whether the solve began from a kept HX.
pub(super) struct KTerms {
    pub per_k: PerK,
    pub kinetic: Vec<f64>,
    pub nonlocal: Option<f64>,
    pub r2: Vec<f64>,
    pub warm: bool,
    /// USPP-S2c: packed `becsum` contribution of this k (empty for NC).
    pub becsum: Vec<f64>,
}
/// Weights of every global k point (the pool's list with pools).
pub(super) fn k_weights(state: &KStartState) -> Vec<f64> {
    state.pool.as_ref().map_or_else(
        || state.blocks.iter().map(|b| b.point.weight).collect(),
        |p| p.weights(),
    )
}
pub(super) struct Solution {
    pub eigenvectors: KOrbitals,
    pub hx: Option<KOrbitals>,
    pub per_k: Vec<PerK>,
}
pub(super) struct Map {
    pub solve: Solution,
    pub warm_start: bool,
    pub density: Vec<f64>,
    pub residuals: Vec<f64>,
    pub energy: EnergyAudit,
    pub timings: PhaseTimings,
    pub(super) input_fields: Fields,
}
fn sum<K: Collective>(comm: &K, v: &[f64]) -> Result<Vec<f64>, ScfError> {
    let mut out = vec![0.; v.len()];
    comm.tree_sum_f64(v, &mut out).map_err(numerical)?;
    Ok(out)
}
pub(super) fn cached_fields<K: Collective>(
    state: &mut KStartState,
    comm: &K,
    cell: &Cell,
    functional: Functional,
    density: &[f64],
    cache: &mut Option<(Vec<f64>, Fields)>,
) -> Result<Fields, ScfError> {
    map::cached_fields(&mut state.common, comm, cell, functional, density, cache)
}
#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate<K: Collective>(
    state: &mut KStartState,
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
    kept: &mut super::k_kept::KeptHx,
    symmetry: &mut Option<super::symmetry::Workspace>,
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
            .map(|((a, b), ve)| a + b + ve)
            .collect()
    } else {
        state
            .ionic
            .iter()
            .zip(&input_fields.hxc)
            .map(|(a, b)| a + b)
            .collect()
    };
    let dims = state.grid.dims();
    let points = dims.iter().product::<usize>();
    let v0 = sum(comm, &[potential.iter().sum::<f64>()])?[0] / points as f64;
    // USPP-S2c: D^eff = D^0 + int V_eff Q from the dense input potential.
    if state.uspp.is_some() {
        super::uspp::update_couplings(state, comm, &[&potential])?;
    }
    // USPP-S2a: the operators' field layout (smooth grid with a dual grid;
    // otherwise the field layer itself and `potential` is moved unchanged).
    let (op_dims, op_axis) = state.operator_field_layout();
    let op_points = op_dims.iter().product::<usize>();
    let potential = state.operator_potential(comm, potential)?;
    timings.potential = clock.elapsed();
    let bands = occupations.len();
    let mut density = vec![0.; state.operator_plane_len()];
    let mut kinetic = 0.;
    let mut nonlocal = 0.;
    let mut band_sum = 0.;
    let mut residual_bound = 0.;
    let mut residuals = vec![0_f64; bands];
    // GK4: ordinary (lean) maps consume only the band sum, the double counting
    // and the residual norms; kinetic, nonlocal, local and zero-mode terms are
    // filled by `complete_audit`. All per-k residual partials and the energy
    // integrals share one element-wise tree sum per map (always on since
    // CL1; the former per-k reduction arm `K_LEAN_ENERGY=off` was retired).
    let band_terms = !lean;
    // GK9 pools: this rank's pool solves its own whole k points on the pool
    // collective (`kc`: serial for one-rank pools); the potential is gathered
    // once, the per-k records are allgathered and the densities exchanged
    // once after the loop.
    let pooled = state.pool.is_some();
    let layout = super::k_pool::KPool::comm_of(state.pool.as_ref());
    let kc = super::k_pool::KComm::new(comm, &layout);
    let mut full_potential = if pooled {
        Some(super::k_pool::FullField::gather(
            comm, op_dims, op_axis, &potential,
        )?)
    } else {
        None
    };
    let mut exchange = state
        .pool
        .as_ref()
        .map(|p| super::k_pool::DensityExchange::new(p, op_dims, op_axis, 1));
    let solved = (|| -> Result<_, ScfError> {
        let mut vectors = Vec::new();
        let mut terms = Vec::new();
        let mut op_potentials: [Option<Arc<[f64]>>; 3] = [None, None, None];
        let nk_local = state.blocks.len();
        for k in 0..nk_local {
            let axis = state.blocks[k].operator.first_axis();
            let op_potential = if let Some(cached) = &op_potentials[axis] {
                Arc::clone(cached)
            } else {
                let mut buf = Vec::new();
                if let Some(full) = full_potential.as_mut() {
                    buf.extend_from_slice(full.for_operator(axis, kc.rank(), kc.size())?);
                } else {
                    let mut planes = crate::grid_dist::PlaneMap::new(
                        op_dims,
                        comm.rank(),
                        comm.size(),
                        op_axis,
                        axis,
                    );
                    planes.a_to_b(comm, &potential, &mut buf)?;
                }
                let shared: Arc<[f64]> = Arc::from(buf);
                op_potentials[axis] = Some(Arc::clone(&shared));
                shared
            };
            let op = &mut state.blocks[k].operator;
            let epoch = op
                .owned_epoch()
                .unwrap_or(0)
                .checked_add(1)
                .ok_or(ScfError::InvalidInput("k potential epoch overflow"))?;
            op.set_shared_potential(Arc::clone(&op_potential), epoch)
                .map_err(numerical)?;
            // USPP-S2c: the generalized operator's preconditioner diagonal.
            let diagonal: Vec<_> = match state.uspp.as_deref_mut() {
                Some(u) => super::uspp::prepare(u, k, &op_potential, epoch, v0)?,
                None => op.diagonal_static().iter().map(|v| v + v0).collect(),
            };
            let initial_hx = kept.prepare(k, &kc, op, &state.orbitals.0[k], &op_potential)?;
            let warm = initial_hx.is_some();
            let mut options = ref_davidson::Options::new(
                bands,
                ethr_ry / 2.,
                occupations.iter().filter(|&&f| f > 0.).count(),
            );
            // GK10B research (`K_FIRST_EMPTY_RULE`, default off): this driver's
            // occupations are fixed and known before the first solve, so the
            // first map may keep the empty-band threshold for empty bands
            // instead of converging every band to the occupied threshold. It
            // changes the map-1 density when no redo follows.
            options.residual_guard_max_threshold_ha =
                ref_davidson::Options::OCCUPIED_RESIDUAL_GUARD_KPOINT_MAX_THRESHOLD_HA;
            options.first_step = first_step
                && !dft_numerics::switches::on(dft_numerics::switches::Id::K_FIRST_EMPTY_RULE);
            options.return_hx = true;
            options.profile = diagnostics;
            let clock = Instant::now();
            let mut calls = Vec::new();
            let mut uspp_sx = None;
            let mut solve = if let Some(u) = state.uspp.as_deref_mut() {
                let (solve, sx) =
                    super::uspp::solve(&kc, u, k, &state.orbitals.0[k], &diagonal, options)?;
                uspp_sx = Some(sx);
                solve
            } else {
                ref_davidson_complex::solve_with_initial_hx(
                    &kc,
                    op,
                    &state.orbitals.0[k],
                    &diagonal,
                    options,
                    initial_hx.as_ref(),
                )
                .map_err(numerical)?
            };
            let guard_bands = options.residual_guard_count();
            let guard_active = guard_bands > 0 && options.occupied_residual_threshold(0).is_some();
            for retry in 0..6 {
                calls.push(super::k_driver::solve_record(
                    &mut solve,
                    k,
                    ethr_ry,
                    first_step && retry == 0,
                    diagnostics,
                ));
                let occupied_done = !guard_active
                    || solve.converged[..guard_bands].iter().all(|&v| v)
                    || solve.record.iterations.len() < options.max_iterations;
                if occupied_done
                    && solve.converged.iter().filter(|&&v| !v).count() <= 5.max(bands / 4)
                {
                    break;
                }
                if retry == 5 {
                    return Err(ScfError::InvalidInput(
                        "complex reference Davidson exhausted six calls",
                    ));
                }
                options.first_step = false;
                solve = if let Some(u) = state.uspp.as_deref_mut() {
                    let (solve, sx) =
                        super::uspp::solve(&kc, u, k, &solve.eigenvectors, &diagonal, options)?;
                    uspp_sx = Some(sx);
                    solve
                } else {
                    ref_davidson_complex::solve(&kc, op, &solve.eigenvectors, &diagonal, options)
                        .map_err(numerical)?
                };
            }
            timings.diagonalization += clock.elapsed();
            let clock = Instant::now();
            let weight = state.blocks[k].point.weight;
            let weights: Vec<_> = occupations.iter().map(|f| f * weight).collect();
            let op = &mut state.blocks[k].operator;
            let hx = solve.hx.take().expect("HX requested");
            // USPP-S2c: generalized residual H x - eps S x.
            let metric = uspp_sx.as_ref().unwrap_or(&solve.eigenvectors);
            let local: Vec<_> = (0..bands)
                .map(|j| {
                    (0..op.local_rows().len())
                        .map(|i| (hx[(i, j)] - solve.eigenvalues[j] * metric[(i, j)]).norm_sqr())
                        .sum()
                })
                .collect();
            let becsum = match state.uspp.as_deref_mut() {
                Some(u) => super::uspp::becsum(&kc, u, k, &solve.eigenvectors, &weights)?,
                None => Vec::new(),
            };
            let (rs, r2) = (Vec::new(), local);
            let kinetic: Vec<_> = if band_terms {
                (0..bands)
                    .map(|j| band_kinetic(op, &solve.eigenvectors, j, weights[j]))
                    .collect()
            } else {
                Vec::new()
            };
            let nonlocal = if band_terms {
                Some(band_nonlocal(op, &kc, &solve.eigenvectors, &weights)?)
            } else {
                None
            };
            // GK9B: a pool of several ranks holds row partials of the squared
            // residual norms and kinetic terms; one pool sum per k makes the
            // records replicated in the pool (one-rank pools hold full rows).
            let (r2, kinetic) = if pooled && kc.size() > 1 {
                pool_sum(&kc, r2, kinetic)?
            } else {
                (r2, kinetic)
            };
            let mut op_density = vec![0.; op.plane_points()];
            // GK17 `K_KEPT_SLABS`: the density pass stores the planes of the
            // leading bands for the next map's kept-HX update. The per-band
            // byte count is rank-independent (grid points / k-solve ranks).
            let pp = op.plane_points();
            let (slab, slab_bands) =
                kept.slab_sink(k, nk_local, bands, 16 * op_points.div_ceil(kc.size()), pp);
            op.band_density_sum_keeping(
                &kc,
                &solve.eigenvectors,
                &weights,
                cell.volume_bohr3(),
                &mut op_density,
                slab,
                slab_bands,
            )
            .map_err(numerical)?;
            if let (Some(ex), Some(pool)) = (exchange.as_mut(), state.pool.as_ref()) {
                ex.add(pool, 0, k, op.first_axis(), &op_density)?;
            } else {
                let mut planes = crate::grid_dist::PlaneMap::new(
                    op_dims,
                    comm.rank(),
                    comm.size(),
                    op_axis,
                    op.first_axis(),
                );
                let mut local_density = Vec::new();
                planes.b_to_a(comm, &op_density, &mut local_density)?;
                for (a, b) in density.iter_mut().zip(local_density) {
                    *a += b;
                }
            }
            let x = Arc::new(solve.eigenvectors);
            kept.retain_with_slabs(k, state, &x, hx, op_potential, slab_bands);
            timings.density += clock.elapsed();
            terms.push(KTerms {
                per_k: PerK {
                    eigenvalues: solve.eigenvalues,
                    residuals: rs,
                    converged: solve.converged,
                    calls,
                },
                kinetic,
                nonlocal,
                r2,
                warm,
                becsum,
            });
            vectors.push(x);
        }
        Ok((vectors, terms))
    })();
    // Without pools every rank holds every k (the rows are distributed); with
    // pools the per-k records of all ranks arrive in global k order.
    let (vectors, terms) = match &state.pool {
        None => solved?,
        Some(pool) => {
            let (vectors, terms) = match solved {
                Ok((v, t)) => (v, Ok(t)),
                Err(e) => (Vec::new(), Err(e)),
            };
            let terms = super::k_pool::allgather(comm, terms, pool.leader())?;
            if terms.len() != pool.nk {
                return Err(ScfError::InvalidInput("k pools: record count"));
            }
            let clock = Instant::now();
            exchange.take().expect("pooled exchange").finish(
                comm,
                pool,
                std::slice::from_mut(&mut density),
            )?;
            timings.density += clock.elapsed();
            (vectors, terms)
        }
    };
    // USPP-S2a: the smooth-grid band density enters the dense field layer.
    let mut density = if state.dual.is_some() {
        let clock = Instant::now();
        let d = state.field_density(comm, density)?;
        timings.density += clock.elapsed();
        d
    } else {
        density
    };
    // USPP-S2c: becsum in global k order, n_aug added on the dense sphere
    // (USPP-S3: the PAW one-centre ledger at this map's rho_out).
    let mut paw_ledger = None;
    if state.uspp.is_some() {
        let clock = Instant::now();
        super::uspp::augment(
            state,
            comm,
            0,
            terms.iter().map(|t| t.becsum.as_slice()),
            &mut density,
        )?;
        paw_ledger = super::uspp::finish_map(state, comm)?;
        timings.density += clock.elapsed();
    }
    // Warm start: any k whose solve began from a kept HX (identical without
    // pools; with pools the flags of every rank's k).
    let warm_start = terms.iter().any(|t| t.warm);
    let k_weights = k_weights(state);
    let mut residual_local = Vec::with_capacity(if pooled { 0 } else { terms.len() * bands });
    let mut per_k = Vec::with_capacity(terms.len());
    // The one-rank loop's accumulation, replayed in global k order.
    for (t, &weight) in terms.into_iter().zip(&k_weights) {
        let weights: Vec<_> = occupations.iter().map(|f| f * weight).collect();
        let mut info = t.per_k;
        // Two independent accumulators: the same order per accumulator as
        // the former interleaved loop.
        for (w, e) in weights.iter().zip(&info.eigenvalues[..bands]) {
            band_sum += w * e;
        }
        if band_terms {
            for v in &t.kinetic[..bands] {
                kinetic += v;
            }
        }
        if let Some(v) = t.nonlocal {
            nonlocal += v;
        }
        if pooled {
            // Full-row norms of a one-rank operator: no reduction.
            info.residuals = t.r2.iter().map(|v| v.sqrt()).collect();
        } else {
            residual_local.extend(t.r2);
        }
        per_k.push(info);
    }
    // GK9 pools: the replayed kinetic term is already global on every rank and
    // enters a tree sum of rank partials below; only rank 0 contributes it
    // (x + 0 = x exactly).
    if pooled && comm.rank() != 0 {
        kinetic = 0.;
    }
    if let Some(s) = symmetry {
        let clock = Instant::now();
        s.apply(&mut state.fields, comm, std::slice::from_mut(&mut density))?;
        timings.density += clock.elapsed();
    }
    let clock = Instant::now();
    let dv = cell.volume_bohr3() / points as f64;
    let integrals = {
        let mut packed = residual_local;
        let r = packed.len();
        if lean {
            packed.push(double_counting_local(dv, &density, &input_fields.hxc));
        } else {
            packed.extend(integral_locals(
                kinetic,
                dv,
                &density,
                input,
                &state.ionic,
                points,
                &input_fields,
            ));
        }
        let mut total = sum(comm, &packed)?;
        for (k, (info, &weight)) in per_k.iter_mut().zip(&k_weights).enumerate() {
            if !pooled {
                info.residuals = total[k * bands..(k + 1) * bands]
                    .iter()
                    .map(|v| v.sqrt())
                    .collect();
            }
            for j in 0..bands {
                residuals[j] = residuals[j].max(info.residuals[j]);
                if !lean {
                    residual_bound += occupations[j] * weight * info.residuals[j];
                }
            }
        }
        if lean {
            let ewald = state.ewald.energy.0;
            let mut harris_foulkes = band_sum - input_fields.hartree + input_fields.xc
                - input_fields.xc_integral
                + ewald;
            if let Some(s) = &input_fields.solvation {
                harris_foulkes += s.ledger.total_ha - s.v_solv_integral;
            }
            if let Some(emb) = state.embedding.as_deref() {
                harris_foulkes += emb.prepared.ion_mm_ha;
            }
            // NaN is an unavailable audit slot (JSON null), never a stop input;
            // `complete_audit` fills every slot before delivery.
            let mut energy = EnergyAudit {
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
                double_counting: total[r],
                band_form: f64::NAN,
                harris_foulkes,
                functional_difference_bound: f64::NAN,
            };
            if let Some(p) = &paw_ledger {
                p.patch(&mut energy);
            }
            timings.energy = clock.elapsed();
            return Ok(Map {
                solve: Solution {
                    eigenvectors: KOrbitals(vectors),
                    hx: None,
                    per_k,
                },
                warm_start,
                density,
                residuals,
                energy,
                timings,
                input_fields,
            });
        }
        total.drain(..r);
        total
    };
    let output_fields = if lean {
        None
    } else {
        Some(cached_fields(
            state, comm, cell, functional, &density, cache,
        )?)
    };
    let (hartree, xc, nlcc, out_solv) = output_fields
        .map_or((f64::NAN, f64::NAN, None, None), |f| {
            (f.hartree, f.xc, f.nlcc, f.solvation)
        });
    let embedding = if lean {
        None
    } else {
        map::embedding_ledger(state.embedding.as_deref(), comm, dv, &density)?
    };
    let ewald = state.ewald.energy.0;
    let mut band_form = band_sum - integrals[2] + hartree + xc + ewald;
    if let Some(s) = &out_solv {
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
    if let Some(emb) = state.embedding.as_deref() {
        harris_foulkes += emb.prepared.ion_mm_ha;
    }
    let functional_difference_bound =
        if let (Some(in_s), Some(out_s)) = (&input_fields.solvation, &out_solv) {
            let l_solv = sum(
                comm,
                &[dv * density
                    .iter()
                    .zip(input)
                    .zip(&in_s.v_solv)
                    .map(|((a, b), v)| (a - b) * v)
                    .sum::<f64>()],
            )?[0];
            (hartree - input_fields.hartree - integrals[5]).abs()
                + (xc - input_fields.xc - (integrals[4] - integrals[5] - l_solv)).abs()
                + (out_s.ledger.total_ha - in_s.ledger.total_ha - l_solv).abs()
                + residual_bound
        } else {
            (hartree - input_fields.hartree - integrals[5]).abs()
                + (xc - input_fields.xc - (integrals[4] - integrals[5])).abs()
                + residual_bound
        };
    let mut energy = EnergyAudit {
        xc_floor: None,
        hubbard: None,
        paw: None,
        nlcc,
        solvation: out_solv.map(|s| s.ledger),
        embedding,
        kinetic: integrals[0],
        local: integrals[1],
        nonlocal,
        local_zero_mode: state.electrons * integrals[3],
        hartree,
        xc,
        ewald,
        band_sum,
        double_counting: integrals[2],
        band_form,
        harris_foulkes,
        functional_difference_bound,
    };
    if let Some(p) = &paw_ledger {
        p.patch(&mut energy);
    }
    timings.energy = clock.elapsed();
    Ok(Map {
        solve: Solution {
            eigenvectors: KOrbitals(vectors),
            hx: None,
            per_k,
        },
        warm_start,
        density,
        residuals,
        energy,
        timings,
        input_fields,
    })
}
#[allow(clippy::too_many_arguments)]
pub(super) fn complete_audit<K: Collective>(
    step: &mut Map,
    state: &mut KStartState,
    comm: &K,
    cell: &Cell,
    functional: Functional,
    input: &[f64],
    occupations: &[f64],
    cache: &mut Option<(Vec<f64>, Fields)>,
) -> Result<(), ScfError> {
    if step.energy.kinetic.is_nan() {
        // GK4 deferred lean map: the per-k band terms in the map's k and band
        // order, then the integrals in the map's slot order (element-wise
        // tree sums, so each slot equals the eager map's value bit for bit).
        // GK9 pools: each rank forms the terms of its own k points with the
        // serial collective and the replay adds all of them in k order.
        let pooled = state.pool.is_some();
        let layout = super::k_pool::KPool::comm_of(state.pool.as_ref());
        let kc = super::k_pool::KComm::new(comm, &layout);
        let local = (|| -> Result<Vec<(Vec<f64>, f64)>, ScfError> {
            let mut terms = Vec::with_capacity(state.blocks.len());
            for (block, x) in state.blocks.iter_mut().zip(&step.solve.eigenvectors.0) {
                let weights: Vec<_> = occupations.iter().map(|f| f * block.point.weight).collect();
                let kinetic: Vec<_> = (0..weights.len())
                    .map(|j| band_kinetic(&block.operator, x, j, weights[j]))
                    .collect();
                let kinetic = if pooled && kc.size() > 1 {
                    pool_sum(&kc, Vec::new(), kinetic)?.1
                } else {
                    kinetic
                };
                terms.push((
                    kinetic,
                    band_nonlocal(&mut block.operator, &kc, x, &weights)?,
                ));
            }
            Ok(terms)
        })();
        let terms = if let Some(pool) = &state.pool {
            super::k_pool::allgather(comm, local, pool.leader())?
        } else {
            local?
        };
        let mut kinetic = 0.;
        let mut nonlocal = 0.;
        for (band_kinetic, band_nonlocal) in terms {
            for v in band_kinetic {
                kinetic += v;
            }
            nonlocal += band_nonlocal;
        }
        if pooled && comm.rank() != 0 {
            // Global on every rank; only rank 0 enters the tree sum.
            kinetic = 0.;
        }
        let points = state.grid.dims().iter().product::<usize>();
        let dv = cell.volume_bohr3() / points as f64;
        let integrals = sum(
            comm,
            &integral_locals(
                kinetic,
                dv,
                &step.density,
                input,
                &state.ionic,
                points,
                &step.input_fields,
            ),
        )?;
        let fields = cached_fields(state, comm, cell, functional, &step.density, cache)?;
        let residual = residual_term(&step.solve.per_k, state, occupations);
        let functional_difference_bound = if let (Some(in_s), Some(out_s)) =
            (&step.input_fields.solvation, &fields.solvation)
        {
            let l_solv = sum(
                comm,
                &[dv * step
                    .density
                    .iter()
                    .zip(input)
                    .zip(&in_s.v_solv)
                    .map(|((a, b), v)| (a - b) * v)
                    .sum::<f64>()],
            )?[0];
            (fields.hartree - step.input_fields.hartree - integrals[5]).abs()
                + (fields.xc - step.input_fields.xc - (integrals[4] - integrals[5] - l_solv)).abs()
                + (out_s.ledger.total_ha - in_s.ledger.total_ha - l_solv).abs()
                + residual
        } else {
            (fields.hartree - step.input_fields.hartree - integrals[5]).abs()
                + (fields.xc - step.input_fields.xc - (integrals[4] - integrals[5])).abs()
                + residual
        };
        let embedding = map::embedding_ledger(state.embedding.as_deref(), comm, dv, &step.density)?;
        let e = &mut step.energy;
        e.kinetic = integrals[0];
        e.local = integrals[1];
        e.nonlocal = nonlocal;
        e.local_zero_mode = state.electrons * integrals[3];
        e.hartree = fields.hartree;
        e.xc = fields.xc;
        e.nlcc = fields.nlcc;
        e.band_form = e.band_sum - e.double_counting + e.hartree + e.xc + e.ewald;
        if let Some(s) = &fields.solvation {
            e.band_form += s.ledger.total_ha;
        }
        if let Some(emb) = &embedding {
            e.band_form += emb.ion_mm_ha;
        }
        e.solvation = fields.solvation.map(|s| s.ledger);
        e.embedding = embedding;
        e.functional_difference_bound = functional_difference_bound;
        // USPP-S3: the PAW parts of the deferred band form and bound.
        if let Some(p) = e.paw.clone() {
            p.complete_band_form(e);
        }
    } else if step.energy.hartree.is_nan() {
        let fields = cached_fields(state, comm, cell, functional, &step.density, cache)?;
        let dv = cell.volume_bohr3() / state.grid.dims().iter().product::<usize>() as f64;
        let differences = sum(
            comm,
            &[
                dv * step
                    .density
                    .iter()
                    .zip(input)
                    .zip(&step.input_fields.hxc)
                    .map(|((a, b), v)| (a - b) * v)
                    .sum::<f64>(),
                dv * step
                    .density
                    .iter()
                    .zip(input)
                    .zip(&step.input_fields.vh)
                    .map(|((a, b), v)| (a - b) * v)
                    .sum::<f64>(),
            ],
        )?;
        let residual = residual_term(&step.solve.per_k, state, occupations);
        let functional_difference_bound = if let (Some(in_s), Some(out_s)) =
            (&step.input_fields.solvation, &fields.solvation)
        {
            let l_solv = sum(
                comm,
                &[dv * step
                    .density
                    .iter()
                    .zip(input)
                    .zip(&in_s.v_solv)
                    .map(|((a, b), v)| (a - b) * v)
                    .sum::<f64>()],
            )?[0];
            (fields.hartree - step.input_fields.hartree - differences[1]).abs()
                + (fields.xc - step.input_fields.xc - (differences[0] - differences[1] - l_solv))
                    .abs()
                + (out_s.ledger.total_ha - in_s.ledger.total_ha - l_solv).abs()
                + residual
        } else {
            (fields.hartree - step.input_fields.hartree - differences[1]).abs()
                + (fields.xc - step.input_fields.xc - (differences[0] - differences[1])).abs()
                + residual
        };
        let embedding = map::embedding_ledger(state.embedding.as_deref(), comm, dv, &step.density)?;
        let e = &mut step.energy;
        e.hartree = fields.hartree;
        e.xc = fields.xc;
        e.nlcc = fields.nlcc;
        e.band_form = e.band_sum - e.double_counting + e.hartree + e.xc + e.ewald;
        if let Some(s) = &fields.solvation {
            e.band_form += s.ledger.total_ha;
        }
        if let Some(emb) = &embedding {
            e.band_form += emb.ion_mm_ha;
        }
        e.solvation = fields.solvation.map(|s| s.ledger);
        e.embedding = embedding;
        e.functional_difference_bound = functional_difference_bound;
        // USPP-S3: the PAW parts of the deferred band form and bound.
        if let Some(p) = e.paw.clone() {
            p.complete_band_form(e);
        }
    }
    if !step.energy.total_hartree().is_finite() {
        return Err(ScfError::NonFinite);
    }
    Ok(())
}

/// Resident-GPU complex k-point map evaluation (P1.d). Executes fields,
/// Davidson solves, residuals, kinetic/nonlocal terms, and density
/// accumulation on GPU while keeping exact CPU energy audit formulas.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate_resident<K: Collective>(
    state: &mut KStartState,
    comm: &K,
    cell: &Cell,
    input: &[f64],
    occupations: &[f64],
    ethr_ry: f64,
    first_step: bool,
    diagnostics: bool,
    cache: &mut Option<(Vec<f64>, Fields)>,
    lean: bool,
    is_redo: bool,
    is_verification: bool,
    resident: &mut super::record::cuda_run::resident::ResidentRun,
) -> Result<Map, ScfError> {
    let mut timings = PhaseTimings::default();
    let clock = Instant::now();
    let input_fields = resident.cached_fields(state, comm, cell, input, cache)?;
    timings.potential = clock.elapsed();

    let (terms, density, diag_time, dens_time) = resident.solve_all_k(
        state,
        occupations,
        ethr_ry,
        first_step,
        diagnostics,
        lean,
        is_redo,
        is_verification,
    )?;
    timings.diagonalization = diag_time;
    timings.density = dens_time;

    let bands = occupations.len();
    let dims = state.grid.dims();
    let points = dims.iter().product::<usize>();
    let dv = cell.volume_bohr3() / points as f64;
    let warm_start = terms.iter().any(|t| t.warm);
    let k_weights = k_weights(state);
    let mut band_sum = 0.0;
    let mut kinetic = 0.0;
    let mut nonlocal = 0.0;
    let mut residual_bound = 0.0;
    let mut residuals = vec![0_f64; bands];
    let mut per_k = Vec::with_capacity(terms.len());

    for (t, &weight) in terms.into_iter().zip(&k_weights) {
        let weights: Vec<f64> = occupations.iter().map(|f| f * weight).collect();
        let mut info = t.per_k;
        for (w, e) in weights.iter().zip(&info.eigenvalues[..bands]) {
            band_sum += w * e;
        }
        if !lean {
            for v in &t.kinetic[..bands] {
                kinetic += v;
            }
        }
        if let Some(v) = t.nonlocal {
            nonlocal += v;
        }
        info.residuals = t.r2.iter().map(|v| v.sqrt()).collect();
        for j in 0..bands {
            residuals[j] = residuals[j].max(info.residuals[j]);
            if !lean {
                residual_bound += occupations[j] * weight * info.residuals[j];
            }
        }
        per_k.push(info);
    }

    let clock = Instant::now();
    if lean {
        let ewald = state.ewald.energy.0;
        let harris_foulkes =
            band_sum - input_fields.hartree + input_fields.xc - input_fields.xc_integral + ewald;
        let energy = EnergyAudit {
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
            double_counting: double_counting_local(dv, &density, &input_fields.hxc),
            band_form: f64::NAN,
            harris_foulkes,
            functional_difference_bound: f64::NAN,
        };
        timings.energy = clock.elapsed();
        return Ok(Map {
            solve: Solution {
                eigenvectors: KOrbitals(Vec::new()),
                hx: None,
                per_k,
            },
            warm_start,
            density,
            residuals,
            energy,
            timings,
            input_fields,
        });
    }

    let integrals = integral_locals(
        kinetic,
        dv,
        &density,
        input,
        &state.ionic,
        points,
        &input_fields,
    );
    let output_fields = resident.cached_fields(state, comm, cell, &density, cache)?;
    let ewald = state.ewald.energy.0;
    let band_form = band_sum - integrals[2] + output_fields.hartree + output_fields.xc + ewald;
    let harris_foulkes =
        band_sum - input_fields.hartree + input_fields.xc - input_fields.xc_integral + ewald;
    let functional_difference_bound = (output_fields.hartree - input_fields.hartree - integrals[5])
        .abs()
        + (output_fields.xc - input_fields.xc - (integrals[4] - integrals[5])).abs()
        + residual_bound;
    let energy = EnergyAudit {
        xc_floor: None,
        hubbard: None,
        paw: None,
        nlcc: output_fields.nlcc,
        solvation: None,
        embedding: None,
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
    timings.energy = clock.elapsed();
    Ok(Map {
        solve: Solution {
            eigenvectors: KOrbitals(Vec::new()),
            hx: None,
            per_k,
        },
        warm_start,
        density,
        residuals,
        energy,
        timings,
        input_fields,
    })
}

/// Resident-GPU deferred audit completion (P1.d): evaluates kinetic/nonlocal
/// expectations and output fields on GPU without downloading orbitals.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(super) fn complete_audit_resident<K: Collective>(
    step: &mut Map,
    state: &mut KStartState,
    comm: &K,
    cell: &Cell,
    input: &[f64],
    occupations: &[f64],
    cache: &mut Option<(Vec<f64>, Fields)>,
    resident: &mut super::record::cuda_run::resident::ResidentRun,
) -> Result<(), ScfError> {
    if step.energy.kinetic.is_nan() {
        let (kinetic, nonlocal) = resident.audit_kinetic_and_nonlocal(state, occupations)?;
        let points = state.grid.dims().iter().product::<usize>();
        let dv = cell.volume_bohr3() / points as f64;
        let integrals = integral_locals(
            kinetic,
            dv,
            &step.density,
            input,
            &state.ionic,
            points,
            &step.input_fields,
        );
        let fields = resident.cached_fields(state, comm, cell, &step.density, cache)?;
        let residual = residual_term(&step.solve.per_k, state, occupations);
        let functional_difference_bound =
            (fields.hartree - step.input_fields.hartree - integrals[5]).abs()
                + (fields.xc - step.input_fields.xc - (integrals[4] - integrals[5])).abs()
                + residual;
        let e = &mut step.energy;
        e.kinetic = integrals[0];
        e.local = integrals[1];
        e.nonlocal = nonlocal;
        e.local_zero_mode = state.electrons * integrals[3];
        e.hartree = fields.hartree;
        e.xc = fields.xc;
        e.nlcc = fields.nlcc;
        e.band_form = e.band_sum - e.double_counting + e.hartree + e.xc + e.ewald;
        e.functional_difference_bound = functional_difference_bound;
    } else if step.energy.hartree.is_nan() {
        let fields = resident.cached_fields(state, comm, cell, &step.density, cache)?;
        let dv = cell.volume_bohr3() / state.grid.dims().iter().product::<usize>() as f64;
        let diff_hxc = dv
            * step
                .density
                .iter()
                .zip(input)
                .zip(&step.input_fields.hxc)
                .map(|((a, b), v)| (a - b) * v)
                .sum::<f64>();
        let diff_vh = dv
            * step
                .density
                .iter()
                .zip(input)
                .zip(&step.input_fields.vh)
                .map(|((a, b), v)| (a - b) * v)
                .sum::<f64>();
        let residual = residual_term(&step.solve.per_k, state, occupations);
        let e = &mut step.energy;
        e.hartree = fields.hartree;
        e.xc = fields.xc;
        e.nlcc = fields.nlcc;
        e.band_form = e.band_sum - e.double_counting + e.hartree + e.xc + e.ewald;
        e.functional_difference_bound = (fields.hartree - step.input_fields.hartree - diff_vh)
            .abs()
            + (fields.xc - step.input_fields.xc - (diff_hxc - diff_vh)).abs()
            + residual;
    }
    if !step.energy.total_hartree().is_finite() {
        return Err(ScfError::NonFinite);
    }
    Ok(())
}

/// One sum over a k pool of two row-partial vectors (kept separate on return).
pub(super) fn pool_sum<K: Collective>(
    kc: &K,
    a: Vec<f64>,
    b: Vec<f64>,
) -> Result<(Vec<f64>, Vec<f64>), ScfError> {
    let n = a.len();
    let mut both = a;
    both.extend(b);
    let mut total = sum(kc, &both)?;
    let b = total.split_off(n);
    Ok((total, b))
}
/// Residual term of the functional-difference bound as the completed audit
/// has always formed it (per-k weight times the occupied residual sum).
fn residual_term(per_k: &[PerK], state: &KStartState, occupations: &[f64]) -> f64 {
    per_k
        .iter()
        .zip(k_weights(state))
        .map(|(s, weight)| {
            weight
                * s.residuals
                    .iter()
                    .zip(occupations)
                    .map(|(r, f)| r * f)
                    .sum::<f64>()
        })
        .sum::<f64>()
}
/// Weighted kinetic energy of band `j` on this rank's rows (summed later).
fn band_kinetic(
    op: &dft_physics::distributed_complex::DistributedComplexHamiltonian,
    x: &dft_physics::data::ComplexMatrix,
    j: usize,
    weight: f64,
) -> f64 {
    weight
        * op.kinetic_diagonal()
            .iter()
            .enumerate()
            .map(|(i, t)| t * x[(i, j)].norm_sqr())
            .sum::<f64>()
}
/// Weighted nonlocal band energy of one k block (collective).
fn band_nonlocal<K: Collective>(
    op: &mut dft_physics::distributed_complex::DistributedComplexHamiltonian,
    comm: &K,
    x: &dft_physics::data::ComplexMatrix,
    weights: &[f64],
) -> Result<f64, ScfError> {
    let mut nl = vec![0.; weights.len()];
    op.nonlocal_band_energies(comm, x, &mut nl)
        .map_err(numerical)?;
    Ok(nl.iter().zip(weights).map(|(e, f)| e * f).sum::<f64>())
}
fn double_counting_local(dv: f64, density: &[f64], hxc: &[f64]) -> f64 {
    dv * density.iter().zip(hxc).map(|(n, v)| n * v).sum::<f64>()
}
/// Rank-local partials of the map's energy integrals, in the fixed slot order
/// kinetic, local, double counting, ionic mean, hxc difference, vh difference.
fn integral_locals(
    kinetic: f64,
    dv: f64,
    density: &[f64],
    input: &[f64],
    ionic: &[f64],
    points: usize,
    fields: &Fields,
) -> [f64; 6] {
    [
        kinetic,
        dv * density.iter().zip(ionic).map(|(n, v)| n * v).sum::<f64>(),
        double_counting_local(dv, density, &fields.hxc),
        ionic.iter().sum::<f64>() / points as f64,
        dv * density
            .iter()
            .zip(input)
            .zip(&fields.hxc)
            .map(|((a, b), v)| (a - b) * v)
            .sum::<f64>(),
        dv * density
            .iter()
            .zip(input)
            .zip(&fields.vh)
            .map(|((a, b), v)| (a - b) * v)
            .sum::<f64>(),
    ]
}

super::checkpoint::record!(PerK {
    eigenvalues,
    residuals,
    converged,
    calls
});
super::checkpoint::record!(KTerms {
    per_k,
    kinetic,
    nonlocal,
    r2,
    warm,
    becsum
});
super::checkpoint::record!(Solution {
    eigenvectors,
    hx,
    per_k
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

impl Map {
    pub(super) fn validate_checkpoint(
        &self,
        state: &KStartState,
        planes: usize,
    ) -> Result<(), ScfError> {
        if state.pool.is_some() {
            return Err(super::checkpoint::invalid("pending k map with k pools"));
        }
        self.input_fields.validate_checkpoint(planes)?;
        if self.density.len() != planes
            || self
                .density
                .iter()
                .chain(&self.residuals)
                .any(|v| !v.is_finite())
            || self.solve.eigenvectors.0.len() != state.blocks.len()
            || self.solve.per_k.len() != state.blocks.len()
        {
            return Err(super::checkpoint::invalid("pending k map shape/values"));
        }
        for (k, (x, b)) in self
            .solve
            .eigenvectors
            .0
            .iter()
            .zip(&state.blocks)
            .enumerate()
        {
            let bands = state.orbitals.0[k].cols();
            let info = &self.solve.per_k[k];
            if x.rows() != b.operator.local_rows().len()
                || x.cols() != bands
                || info.eigenvalues.len() != bands
                || info.residuals.len() != bands
                || info.converged.len() != bands
                || x.as_slice()
                    .iter()
                    .any(|v| !v.re.is_finite() || !v.im.is_finite())
                || info
                    .eigenvalues
                    .iter()
                    .chain(&info.residuals)
                    .any(|v| !v.is_finite())
            {
                return Err(super::checkpoint::invalid("pending k orbital shape/values"));
            }
        }
        if let Some(hx) = &self.solve.hx
            && (hx.0.len() != state.blocks.len()
                || hx.0.iter().zip(&self.solve.eigenvectors.0).any(|(h, x)| {
                    h.rows() != x.rows()
                        || h.cols() != x.cols()
                        || h.as_slice()
                            .iter()
                            .any(|v| !v.re.is_finite() || !v.im.is_finite())
                }))
        {
            return Err(super::checkpoint::invalid("pending k HX shape/values"));
        }
        Ok(())
    }
}
