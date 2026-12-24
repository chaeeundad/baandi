//! Post-SCF derivatives of E, or F at fixed temperature/electron constraints.
//! No occupation-response term is added: stationarity of F cancels it together
//! with orbital/density response. The supplied model must be the state model.
use crate::{
    ScfError, ScfOptions, ScfResult, SpeciesPotential, model::collinear::CollinearResult,
    model::finite_temperature::FiniteTResult,
};
use dft_basis::FftGridSpec;
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_numerics::linalg::ComplexMatrix;
use dft_physics::{data::*, ewald, forces as terms, hamiltonian::Species};

#[derive(Clone, Debug)]
pub struct DerivativeEntry {
    pub active: bool,
    pub energy_ha: Option<f64>,
    pub included_in: &'static str,
    pub dependencies: Vec<&'static str>,
    pub term_id: &'static str,
    pub owner: &'static str,
    pub force_available: bool,
    pub stress_available: bool,
    pub reason: &'static str,
}
/// Every physical term in the supported fixed-cell NC functional. Audit-only
/// band sums and double-counting integrals are not independent energy terms.
pub fn derivative_ledger() -> Vec<DerivativeEntry> {
    [
        (
            "kinetic",
            "physics::kinetic",
            "stationary fixed plane-wave basis",
        ),
        (
            "local",
            "physics::forces",
            "ionic structure-factor derivative",
        ),
        (
            "nonlocal",
            "physics::forces",
            "Hermitian projector derivative",
        ),
        (
            "hartree",
            "physics::hartree",
            "no explicit ionic dependence",
        ),
        (
            "xc",
            "physics::xc",
            "valence response cancels by stationarity",
        ),
        (
            "core",
            "physics::forces",
            "moving core against XC potential",
        ),
        ("ewald", "physics::ewald", "real and reciprocal derivatives"),
        (
            "entropy",
            "engine::occupations",
            "stationary free energy at fixed theta,N,M",
        ),
    ]
    .into_iter()
    .map(|(term_id, owner, reason)| DerivativeEntry {
        active: true,
        energy_ha: None,
        included_in: "E",
        dependencies: Vec::new(),
        term_id,
        owner,
        reason,
        force_available: true,
        stress_available: false,
    })
    .collect()
}
/// The DFT+U term (ADR 0066): active with a Hubbard model; forces and stress
/// are not available in DFTU-1, so a force, stress or relaxation request on
/// an active model fails closed through [`require_complete`].
pub fn hubbard_entry(active: bool) -> DerivativeEntry {
    DerivativeEntry {
        active,
        energy_ha: None,
        included_in: "E",
        dependencies: Vec::new(),
        term_id: "hubbard",
        owner: "physics::hubbard",
        force_available: false,
        stress_available: false,
        reason: "DFT+U Hellmann-Feynman projector derivatives are DFTU-2 (ADR 0066 section 7)",
    }
}
/// USPP-S2c (ADR 0067 decision 9): the overlap (`dS/dR` Pulay term with
/// `D^eff - eps q`) and augmentation (`int V_eff dQ/dR`) derivatives of an
/// ultrasoft run. Active with an ultrasoft species. USPP-S4a: forces are
/// available; USPP-S4b: the frozen-Miller stress is available
/// (`dft_physics::uspp::derivatives`, both validated against central finite
/// differences of the converged energy).
pub fn uspp_entries(active: bool) -> Vec<DerivativeEntry> {
    [
        (
            "uspp_overlap",
            "physics::uspp",
            "generalized nonlocal + overlap force and frozen-Miller stress with D^eff - eps q (USPP-S4a/S4b; ADR 0067 decision 9)",
        ),
        (
            "uspp_augmentation",
            "physics::uspp",
            "augmentation force -int V_eff dQ/dR and strain derivative of Q_ij(G) (USPP-S4a/S4b; ADR 0067 decision 9)",
        ),
    ]
    .into_iter()
    .map(|(term_id, owner, reason)| DerivativeEntry {
        active,
        energy_ha: None,
        included_in: "E",
        dependencies: Vec::new(),
        term_id,
        owner,
        reason,
        force_available: true,
        stress_available: true,
    })
    .collect()
}
/// [`derivative_ledger`] with the USPP entries appended (active when an
/// ultrasoft species is present).
pub fn derivative_ledger_with_uspp(active: bool) -> Vec<DerivativeEntry> {
    let mut ledger = derivative_ledger();
    ledger.extend(uspp_entries(active));
    ledger
}
/// USPP-S3 (design 8.1, 8.3): the PAW one-centre derivative row (`d Delta
/// E_PAW / dR` through `rho_ij`, `D^PAW` in the generalized nonlocal force).
/// Active with a PAW species. USPP-S4a: the force is available (no explicit
/// term: the one-centre sphere moves rigidly with the atom, so the whole
/// effect enters through `D^PAW` inside `D^eff`); USPP-S4b: the stress
/// likewise (the one-centre spheres do not deform under strain).
pub fn paw_entry(active: bool) -> DerivativeEntry {
    DerivativeEntry {
        active,
        energy_ha: None,
        included_in: "E",
        dependencies: Vec::new(),
        term_id: "paw_one_center",
        owner: "physics::paw",
        reason: "PAW one-centre force and stress through D^PAW in the generalized nonlocal derivative (no explicit term, USPP-S4a/S4b; ADR 0067 decision 9)",
        force_available: true,
        stress_available: true,
    }
}
/// [`derivative_ledger_with_uspp`] with the PAW row appended (active when a
/// PAW species is present).
pub fn derivative_ledger_with_paw(active: bool) -> Vec<DerivativeEntry> {
    let mut ledger = derivative_ledger_with_uspp(true);
    ledger.push(paw_entry(active));
    ledger
}
/// [`derivative_ledger`] with the Hubbard entry appended.
pub fn derivative_ledger_with_hubbard(active: bool) -> Vec<DerivativeEntry> {
    let mut ledger = derivative_ledger();
    ledger.push(hubbard_entry(active));
    ledger
}
/// Check the complete active ledger before calculating any derivative. Hosts
/// adding a physical term must append its capability here, never omit it.
pub fn require_complete(ledger: &[DerivativeEntry]) -> Result<(), String> {
    let missing: Vec<_> = ledger
        .iter()
        .filter(|e| e.active && !e.force_available)
        .map(|e| e.term_id)
        .collect();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "observables.forces: incomplete derivative coverage: {}; disable this request or select a validated combination",
            missing.join(", ")
        ))
    }
}

#[derive(Debug)]
pub struct ForceResult {
    pub verification: &'static str,
    pub ledger: Vec<DerivativeEntry>,
    pub units: &'static str,
    pub quantity: &'static str,
    pub values: Vec<[f64; 3]>,
    pub ewald: Vec<[f64; 3]>,
    pub local: Vec<[f64; 3]>,
    pub nonlocal: Vec<[f64; 3]>,
    pub core: Vec<[f64; 3]>,
    /// Explicit active-U projector force; absent for inactive/U=0 models.
    pub hubbard: Option<Vec<[f64; 3]>>,
    pub solvation: Option<Vec<[f64; 3]>>,
    pub embedding: Option<Vec<[f64; 3]>>,
    pub mm_forces: Option<Vec<[f64; 3]>>,
    pub pulay: Option<Vec<[f64; 3]>>,
    /// USPP-S4a: the augmentation force `-int V_eff dQ/dR` (`None` without an
    /// ultrasoft or PAW species). With it, `nonlocal` is the generalized
    /// nonlocal + overlap force with `D^eff - eps q`.
    pub augmentation: Option<Vec<[f64; 3]>>,
    pub net_force: [f64; 3],
    pub maximum_absolute_component: f64,
    pub elapsed: std::time::Duration,
    pub band_passes: usize,
    /// GD1: wall seconds per stage of this evaluation, in execution order
    /// (observation only; per rank).
    pub timings: Vec<(&'static str, f64)>,
}
/// Explicit borrowed stationary electronic state/model view. This API deliberately
/// does not accept a density-only checkpoint as a stationary electronic state.
/// Callers must retain the exact cell, atoms, potentials and options used to
/// produce `electronic`; matching dimensions alone do not establish identity.
pub enum ElectronicState<'a> {
    Fixed(&'a ScfResult),
    Collinear(&'a CollinearResult),
    FiniteTemperature(&'a FiniteTResult),
    /// Reference spin/Fermi-Dirac delivery (`refscf::electronic`): scalar FD,
    /// collinear fixed sector and collinear FD. Occupations carry the channel
    /// capacity (2 unpolarized, 1 per spin channel) and exclude k weights.
    Reference(&'a crate::refscf::electronic::Run),
}
/// One occupied k block of a derivative: point (with weight), complete
/// replicated coefficients in the `options.basis(cell, k, 1)` order, and the
/// occupations without k weight.
pub(crate) type DerivativeBlock<'a> = (KPoint, &'a ComplexMatrix, &'a [f64]);

/// MPI-DERIV: evaluate the per-block part `eval` of a derivative (a fixed
/// number `stride` of values per block) and hand every part to `accumulate` in
/// global block order. Without an active communicator (threads-only path) the
/// blocks are evaluated and accumulated one after the other, exactly as the
/// former single loop. With two or more ranks each rank evaluates a contiguous
/// range of blocks (`dft_mpi::block_counts`), and one allgatherv delivers all
/// parts to every rank; the accumulation then runs in the same global order on
/// the same values, so the result is bit-identical to the replicated
/// evaluation and independent of the rank count. Requires the replicated
/// delivered state (every rank holds every block), which the reference
/// delivery guarantees. Each rank's segment starts with a status value so a
/// failure on one rank is reported on all ranks instead of leaving the others
/// waiting in the collective.
pub(crate) fn accumulate_blocks(
    blocks: &[DerivativeBlock<'_>],
    stride: usize,
    mut eval: impl FnMut(&DerivativeBlock<'_>, &mut [f64]) -> Result<(), ScfError>,
    mut accumulate: impl FnMut(&[f64]),
) -> Result<(), ScfError> {
    use dft_mpi::Collective;
    let Some(comm) = crate::parallel::SharedComm::active() else {
        let mut part = vec![0.0; stride];
        for block in blocks {
            eval(block, &mut part)?;
            accumulate(&part);
        }
        return Ok(());
    };
    let counts = dft_mpi::block_counts(blocks.len(), comm.size());
    let first = dft_mpi::block_displacements(&counts)[comm.rank()];
    let own = &blocks[first..first + counts[comm.rank()]];
    let mut local = vec![0.0; 1 + own.len() * stride];
    let mut failure = None;
    if stride > 0 {
        for (block, slot) in own.iter().zip(local[1..].chunks_exact_mut(stride)) {
            if let Err(e) = eval(block, slot) {
                failure = Some(e);
                local[0] = 1.0;
                break;
            }
        }
    }
    let counts: Vec<_> = counts.iter().map(|c| 1 + c * stride).collect();
    let mut all = vec![0.0; counts.iter().sum()];
    comm.allgatherv_f64(&local, &counts, &mut all)
        .map_err(|e| ScfError::Numerical(format!("derivative block gather: {e}")))?;
    if let Some(e) = failure {
        return Err(e);
    }
    let mut at = 0;
    for &count in &counts {
        if all[at] != 0.0 {
            return Err(ScfError::Numerical(
                "derivative block evaluation failed on another rank".into(),
            ));
        }
        at += count;
    }
    if stride == 0 {
        return Ok(());
    }
    let mut at = 0;
    for count in counts {
        for values in all[at + 1..at + count].chunks_exact(stride) {
            accumulate(values);
        }
        at += count;
    }
    Ok(())
}
impl<'a> ElectronicState<'a> {
    /// Channel densities (one unpolarized, up/down collinear), electrons/Bohr^3.
    pub(crate) fn densities(&self) -> Result<Vec<&'a Array3<f64>>, ScfError> {
        Ok(match *self {
            Self::Fixed(r) => vec![&r.density],
            Self::FiniteTemperature(r) => vec![&r.state.density],
            Self::Collinear(r) => {
                let dft_physics::spin::SpinDensity::Collinear { channels, .. } = &r.density else {
                    return Err(ScfError::InvalidInput(
                        "forces.spin: collinear density required",
                    ));
                };
                channels.iter().collect()
            }
            Self::Reference(r) => r.density.iter().collect(),
        })
    }
    /// Every (spin, k) block with its occupations, spin-major.
    pub(crate) fn blocks(&self) -> Vec<DerivativeBlock<'a>> {
        match *self {
            Self::Fixed(r) => r
                .k_points
                .iter()
                .map(|k| (k.point, &k.solution.eigenvectors, r.occupations.as_slice()))
                .collect(),
            Self::FiniteTemperature(r) => r
                .state
                .k_points
                .iter()
                .enumerate()
                .map(|(k, p)| (p.point, &p.solution.eigenvectors, r.occupations.block(0, k)))
                .collect(),
            Self::Collinear(r) => r
                .k_points
                .iter()
                .enumerate()
                .flat_map(|(s, ks)| {
                    ks.iter().enumerate().map(move |(k, p)| {
                        (
                            p.point,
                            &p.solution.eigenvectors,
                            r.finite_occupations
                                .as_ref()
                                .map_or(r.occupations[s].as_slice(), |f| f.block(s, k)),
                        )
                    })
                })
                .collect(),
            Self::Reference(r) => r
                .blocks
                .iter()
                .flatten()
                .map(|b| (b.point, &b.orbitals, b.occupations.as_slice()))
                .collect(),
        }
    }
    /// Eigenvalues (Ha) of every block, in the order of [`Self::blocks`].
    pub(crate) fn eigenvalues(&self) -> Vec<&'a [f64]> {
        match *self {
            Self::Fixed(r) => r
                .k_points
                .iter()
                .map(|k| k.solution.eigenvalues.as_slice())
                .collect(),
            Self::FiniteTemperature(r) => r
                .state
                .k_points
                .iter()
                .map(|k| k.solution.eigenvalues.as_slice())
                .collect(),
            Self::Collinear(r) => r
                .k_points
                .iter()
                .flatten()
                .map(|k| k.solution.eigenvalues.as_slice())
                .collect(),
            Self::Reference(r) => r
                .blocks
                .iter()
                .flatten()
                .map(|b| b.eigenvalues_ha.as_slice())
                .collect(),
        }
    }
    /// Sampled k points of the first channel (all channels share the mesh).
    pub(crate) fn points(&self) -> Vec<KPoint> {
        match *self {
            Self::Fixed(r) => r.k_points.iter().map(|k| k.point).collect(),
            Self::FiniteTemperature(r) => r.state.k_points.iter().map(|k| k.point).collect(),
            Self::Collinear(r) => r.k_points[0].iter().map(|k| k.point).collect(),
            Self::Reference(r) => r.blocks[0].iter().map(|b| b.point).collect(),
        }
    }
}
pub struct ForceState<'a> {
    pub cell: &'a Cell,
    pub atoms: &'a [Atom],
    pub potentials: &'a [SpeciesPotential<'a>],
    pub options: &'a ScfOptions,
    pub electronic: ElectronicState<'a>,
    pub density_floor: Option<f64>,
    /// Exact spatial operations used by the SCF, empty when symmetry is off.
    pub symmetry: &'a [dft_geometry::symmetry::SymmetryOperation],
}

/// Outcome of the shared derivative preconditions ([`validate`]).
pub(crate) struct Validated {
    pub(crate) verification: &'static str,
    pub(crate) ledger: Vec<DerivativeEntry>,
    pub(crate) quantity: &'static str,
}

pub fn forces(state: &ForceState<'_>) -> Result<ForceResult, ScfError> {
    if state.options.mixed_basis.is_some() {
        return crate::mixed_basis::forces(state);
    }
    let start = std::time::Instant::now();
    let validated = validate(state)?;
    let mut timings = vec![("validate", start.elapsed().as_secs_f64())];
    let mut clock = std::time::Instant::now();
    let mut lap = |name: &'static str, timings: &mut Vec<(&'static str, f64)>| {
        timings.push((name, clock.elapsed().as_secs_f64()));
        clock = std::time::Instant::now();
    };
    let Validated {
        verification,
        ledger,
        quantity,
    } = validated;
    let densities = state.electronic.densities()?;
    let blocks = state.electronic.blocks();
    let mut density = densities[0].clone();
    if densities.len() == 2 {
        density += densities[1];
    }
    let volume = state.cell.volume_bohr3();
    let density_basis = state.options.density_sphere(state.cell)?;
    let dims: [usize; 3] = density
        .shape()
        .try_into()
        .map_err(|_| ScfError::InvalidInput("forces.density: invalid shape"))?;
    let dg = FftGridSpec::new(&density_basis, &density_basis, Some(dims))?;
    // One Species entry per input atom prevents grouping from permuting output.
    let positions: Vec<_> = state
        .atoms
        .iter()
        .map(|a| {
            state
                .cell
                .fractional_to_cartesian_bohr(a.fractional_position.map(|x| x.rem_euclid(1.0)))
        })
        .collect();
    let species: Vec<_> = state
        .atoms
        .iter()
        .zip(&positions)
        .map(|(a, p)| {
            let potential = state
                .potentials
                .iter()
                .find(|s| s.label == a.species)
                .ok_or(ScfError::InvalidInput("forces.species: missing potential"))?
                .potential;
            Ok(Species {
                potential,
                positions_bohr: std::slice::from_ref(p),
            })
        })
        .collect::<Result<_, ScfError>>()?;
    let mut fft = FftPlan3d::new(dims)?;
    let mut reciprocal = Array3::zeros(dims);
    fft.to_reciprocal(&density.mapv(|x| Complex64::new(x, 0.0)), &mut reciprocal)?;
    let density_g = dg.gather(&reciprocal)?;
    lap("setup", &mut timings);
    let shells = shell_values(&species, &density_basis, volume, false)?;
    lap("shells", &mut timings);
    let mut local = terms::local_or_core_cached(
        &density_basis,
        volume,
        &species,
        &density_g,
        false,
        shells.as_ref(),
    )?;
    lap("local", &mut timings);
    let core_density = dft_physics::density::core_density_cached(
        &density_basis,
        &dg,
        volume,
        &species,
        &mut fft,
        shells.as_ref(),
    )?;
    let mut core = if let Some(core_density) = &core_density {
        let mut scratch = Array3::zeros(dims);
        let potential = if densities.len() == 1 {
            state
                .options
                .evaluate_xc_for_derivatives(
                    &density,
                    Some(core_density),
                    &mut scratch,
                    state.cell,
                    &mut fft,
                    state.density_floor,
                    false,
                )?
                .0
                .potential
        } else {
            use dft_physics::spin::{SpinFunctional, SpinXc, SpinXcResponse};
            if state.density_floor.is_some() {
                return Err(ScfError::InvalidInput(
                    "forces.spin: density floor unavailable",
                ));
            }
            let kind = match state.options.functional {
                crate::Functional::LdaPw => SpinFunctional::LdaPw,
                crate::Functional::Pbe => SpinFunctional::Pbe,
                _ => {
                    return Err(ScfError::InvalidInput(
                        "forces.spin: polarized PZ unavailable",
                    ));
                }
            };
            let mut xc = SpinXc::new(kind, state.cell, dims)?;
            let mut out = SpinXcResponse::new(dims);
            xc.evaluate_with_core(
                &[densities[0].clone(), densities[1].clone()],
                Some(core_density),
                &mut out,
            )?;
            (&out.potentials[0] + &out.potentials[1]) * 0.5
        };
        lap("core_xc", &mut timings);
        fft.to_reciprocal(&potential.mapv(|x| Complex64::new(x, 0.0)), &mut reciprocal)?;
        terms::local_or_core_cached(
            &density_basis,
            volume,
            &species,
            &dg.gather(&reciprocal)?,
            true,
            shells.as_ref(),
        )?
    } else {
        vec![[0.0; 3]; state.atoms.len()]
    };
    lap("core", &mut timings);
    let ions: Vec<_> = state
        .atoms
        .iter()
        .zip(&species)
        .map(|(a, s)| ewald::Ion {
            charge: s.potential.z_valence(),
            fractional_position: a.fractional_position,
        })
        .collect();
    let mut ewald = ewald::forces(state.cell, &ions, ewald::EwaldOptions::default())?;
    lap("ewald", &mut timings);
    let mut nonlocal = vec![[0.0; 3]; state.atoms.len()];
    let mut band_passes = 0;
    // GD1: one projector/gradient GEMM per atom and k (the per-k operator
    // build with scalar loops, `DERIV_NL_GEMM=off`, and the unmeasured
    // band-first variant `FORCE_BAND_FIRST` were retired in CL1).
    let tables = projector_tables(state, &species, blocks.len(), false)?;
    let per_atom = tables_per_atom(&species, &tables);
    lap("nonlocal_tables", &mut timings);
    // USPP-S4a: ultrasoft / PAW runs take the generalized nonlocal + overlap
    // force and the augmentation force; norm-conserving runs never enter it.
    let mut augmentation = None;
    if crate::refscf::uspp::active(state.potentials)? {
        let (generalized, aug) = augmented_forces(
            state,
            &species,
            &blocks,
            &per_atom,
            &density_basis,
            &dg,
            &density_g,
            &densities,
            &density,
            core_density.as_ref(),
            &mut fft,
        )?;
        nonlocal = generalized;
        augmentation = Some(aug);
    } else {
        // MPI-DERIV: per-k parts distributed over ranks, accumulated in k order.
        accumulate_blocks(
            &blocks,
            3 * state.atoms.len(),
            |(point, orbitals, occupations), out| {
                let basis = state.options.basis(state.cell, point.fractional, 1.0)?;
                let occupations: Vec<_> = occupations.iter().map(|f| f * point.weight).collect();
                let part = dft_physics::stress::nonlocal_k_derivatives(
                    &basis,
                    volume,
                    &species,
                    &per_atom,
                    orbitals,
                    &occupations,
                    false,
                )?
                .0;
                if part.len() != out.len() / 3 {
                    return Err(ScfError::InvalidInput("nonlocal forces: atom count"));
                }
                for (slot, value) in out.as_chunks_mut::<3>().0.iter_mut().zip(part) {
                    slot.copy_from_slice(&value);
                }
                Ok(())
            },
            |part| {
                for (sum, part) in nonlocal.iter_mut().zip(part.as_chunks::<3>().0) {
                    for axis in 0..3 {
                        sum[axis] += part[axis];
                    }
                }
            },
        )?;
    }
    band_passes += blocks.iter().map(|b| b.2.len()).sum::<usize>();
    lap("nonlocal", &mut timings);
    let mut solvation = if let Some(config) = &state.options.solvation {
        let solv_ions: Vec<_> = state
            .atoms
            .iter()
            .zip(&species)
            .map(|(a, s)| dft_physics::solvation::IonicPseudoCharge {
                charge: s.potential.z_valence(),
                fractional_position: a.fractional_position,
                width_bohr: config.ionic_width_bohr,
            })
            .collect();
        let forces = if let Some(comm) = crate::parallel::SharedComm::active() {
            evaluate_solvation_forces(&comm, state.cell, dims, &density, &solv_ions, config)?
        } else {
            evaluate_solvation_forces(
                &crate::refscf::metric::Serial,
                state.cell,
                dims,
                &density,
                &solv_ions,
                config,
            )?
        };
        lap("solvation", &mut timings);
        Some(forces)
    } else {
        None
    };
    let (mut embedding, mm_forces) = if let Some(config) = state.options.embedding.as_deref() {
        let prepared =
            dft_physics::embedding::prepare(state.cell, dims, &density_basis, &ions, config)?;
        let mm = if prepared.mm_charges.is_empty() {
            None
        } else {
            let f_el = dft_physics::embedding::mm_electronic_forces(
                state.cell,
                dims,
                &density_basis,
                &density_g,
                &prepared.mm_charges,
            )?;
            let total_mm: Vec<[f64; 3]> = prepared
                .mm_ion_forces_ha_bohr
                .iter()
                .zip(&f_el)
                .map(|(fi, fe)| std::array::from_fn(|a| fi[a] + fe[a]))
                .collect();
            Some(total_mm)
        };
        lap("embedding", &mut timings);
        (Some(prepared.qm_ion_forces_ha_bohr), mm)
    } else {
        (None, None)
    };
    let hubbard = hubbard_forces(state)?;
    if hubbard.is_some() {
        lap("hubbard", &mut timings);
    }
    let symmetrize_clock = std::time::Instant::now();
    for term in [&mut ewald, &mut local, &mut nonlocal, &mut core] {
        symmetrize(state.cell, term, state.symmetry)?;
    }
    if let Some(term) = &mut solvation {
        symmetrize(state.cell, term, state.symmetry)?;
    }
    if let Some(term) = &mut embedding {
        symmetrize(state.cell, term, state.symmetry)?;
    }
    if let Some(term) = &mut augmentation {
        symmetrize(state.cell, term, state.symmetry)?;
    }
    let mut result = assemble(
        Validated {
            verification,
            ledger,
            quantity,
        },
        ewald,
        local,
        nonlocal,
        core,
        solvation,
        embedding,
        mm_forces,
        band_passes,
        timings,
        start,
    )?;
    if let Some(h) = &hubbard {
        for (total, term) in result.values.iter_mut().zip(h) {
            for axis in 0..3 {
                total[axis] += term[axis];
            }
        }
        if result.values.iter().flatten().any(|f| !f.is_finite()) {
            return Err(ScfError::NonFinite);
        }
        result.net_force = std::array::from_fn(|a| result.values.iter().map(|f| f[a]).sum());
        result.maximum_absolute_component = result
            .values
            .iter()
            .flatten()
            .map(|v| v.abs())
            .fold(0.0, f64::max);
    }
    result.hubbard = hubbard;
    if let Some(aug) = augmentation {
        add_augmentation(&mut result, aug)?;
    }
    result
        .timings
        .push(("symmetrize", symmetrize_clock.elapsed().as_secs_f64()));
    Ok(result)
}

/// Active-U pure-PW force admission. The shared Hubbard entry deliberately stays
/// unavailable for mixed basis, stress and other unqualified routes.
fn hubbard_force_delivery<'a>(
    state: &ForceState<'a>,
) -> Result<Option<&'a crate::refscf::hubbard::HubbardDelivery>, ScfError> {
    let delivered = match state.electronic {
        ElectronicState::Reference(run) => run.hubbard.as_ref(),
        _ => None,
    };
    let active = state.options.hubbard.as_ref().is_some_and(|h| h.active());
    if (active || delivered.is_some_and(|h| h.active))
        && state.options.hubbard.as_deref() != delivered.map(|h| &h.model)
    {
        return Err(ScfError::InvalidInput(
            "observables.forces: Hubbard model differs from the delivered state",
        ));
    }
    if !active {
        return Ok(None);
    }
    use dft_mpi::Collective;
    if state.options.mixed_basis.is_some()
        || crate::refscf::uspp::active(state.potentials)?
        || state.options.solvation.is_some()
        || state.options.embedding.is_some()
        || !state.symmetry.is_empty()
        || crate::parallel::SharedComm::active().is_some_and(|c| c.size() > 1)
    {
        return Err(ScfError::InvalidInput(
            "observables.forces: active-U requires serial NC pure PW without symmetry, solvation or embedding; other routes remain gated",
        ));
    }
    let ElectronicState::Reference(run) = state.electronic else {
        return Err(ScfError::InvalidInput(
            "observables.forces: active-U requires the electronic reference delivery",
        ));
    };
    let h = run
        .hubbard
        .as_ref()
        .filter(|h| h.active)
        .ok_or(ScfError::InvalidInput(
            "observables.forces: missing active Hubbard delivery",
        ))?;
    if !run.converged || h.n_out.spins() != run.blocks.len() {
        return Err(ScfError::InvalidInput(
            "observables.forces: unconverged or inconsistent Hubbard delivery",
        ));
    }
    Ok(Some(h))
}

/// Explicit Hubbard force from the delivered output occupations and orbitals.
/// Rebuilds the same full radial AO set as SCF, including non-U neighbours.
/// Occupations in a scalar Run contain capacity two; the physics kernel uses
/// per-spin occupations and applies that multiplicity exactly once.
fn hubbard_forces(state: &ForceState<'_>) -> Result<Option<AtomVectors>, ScfError> {
    use dft_numerics::linalg::{MatrixOp, gemm};
    use dft_physics::hubbard::{self as h, AoChannel, Site, projectors};
    let Some(delivery) = hubbard_force_delivery(state)? else {
        return Ok(None);
    };
    let ElectronicState::Reference(run) = state.electronic else {
        unreachable!("checked reference delivery")
    };
    let err = |e: h::HubbardError| ScfError::Numerical(format!("Hubbard forces: {e}"));
    let la = |e: dft_numerics::linalg::LinalgError| ScfError::Numerical(e.to_string());
    let mut channels = Vec::new();
    let mut column_atoms = Vec::new();
    let mut selected = Vec::new();
    let mut sites = Vec::new();
    for (atom, a) in state.atoms.iter().enumerate() {
        let pp = state
            .potentials
            .iter()
            .find(|p| p.label == a.species)
            .ok_or(ScfError::InvalidInput("Hubbard forces: missing potential"))?
            .potential;
        for (channel, w) in pp.atomic_wavefunctions().unwrap_or(&[]).iter().enumerate() {
            if w.l > h::MAX_L {
                continue;
            }
            let offset = column_atoms.len();
            channels.push(AoChannel {
                atom,
                position_cartesian_bohr: state
                    .cell
                    .fractional_to_cartesian_bohr(a.fractional_position),
                potential: pp,
                channel,
                l: w.l,
            });
            column_atoms.extend(std::iter::repeat_n(atom, 2 * w.l + 1));
            if let Some(shell) = delivery
                .model
                .shells
                .iter()
                .find(|s| s.species == a.species && s.channel == channel)
            {
                selected.extend(offset..column_atoms.len());
                sites.push(Site {
                    atom,
                    l: w.l,
                    u_eff_ha: shell.u_eff_ha(),
                });
            }
        }
    }
    let mut potential = h::Occupations::for_sites(run.blocks.len(), &sites).map_err(err)?;
    h::potential(&delivery.n_out, &sites, &mut potential).map_err(err)?;
    let mut forces = vec![[0.; 3]; state.atoms.len()];
    for (spin, blocks) in run.blocks.iter().enumerate() {
        for (k, b) in blocks.iter().enumerate() {
            let basis = state.options.basis(state.cell, b.point.fractional, 1.0)?;
            let ao = projectors::atomic_orbital_columns(
                &basis,
                state.cell.volume_bohr3(),
                &channels,
                state.options.radial_even_rule,
            )
            .map_err(err)?;
            let columns = projectors::hubbard_columns(&ao, &selected, delivery.model.projector, k)
                .map_err(err)?
                .columns;
            let p =
                gemm(&columns, MatrixOp::Adjoint, &b.orbitals, MatrixOp::Identity).map_err(la)?;
            let weights: Vec<_> = b
                .occupations
                .iter()
                .map(|f| f * b.point.weight / potential.multiplicity())
                .collect();
            let momenta: Vec<_> = basis.momenta().iter().map(|q| q.cartesian).collect();
            for (atom, f) in forces.iter_mut().enumerate() {
                for (axis, value) in f.iter_mut().enumerate() {
                    let dao =
                        h::forces::atomic_displacement(&ao, &momenta, &column_atoms, atom, axis)
                            .map_err(err)?;
                    let dc = h::forces::projector_derivative(
                        &ao,
                        &dao,
                        &selected,
                        delivery.model.projector,
                        k,
                    )
                    .map_err(err)?;
                    let dp = gemm(&dc, MatrixOp::Adjoint, &b.orbitals, MatrixOp::Identity)
                        .map_err(la)?;
                    *value -= h::forces::energy_derivative(&p, &dp, &potential, spin, &weights)
                        .map_err(err)?;
                }
            }
        }
    }
    Ok(Some(forces))
}

/// USPP-S4a: add the augmentation force to the assembled totals (net force
/// and largest component recomputed) and record it as its own term.
fn add_augmentation(result: &mut ForceResult, aug: Vec<[f64; 3]>) -> Result<(), ScfError> {
    if aug.len() != result.values.len() {
        return Err(ScfError::InvalidInput("forces.augmentation: atom count"));
    }
    for (v, a) in result.values.iter_mut().zip(&aug) {
        for axis in 0..3 {
            v[axis] += a[axis];
        }
    }
    if result.values.iter().flatten().any(|f| !f.is_finite()) {
        return Err(ScfError::NonFinite);
    }
    result.net_force = std::array::from_fn(|a| result.values.iter().map(|f| f[a]).sum());
    result.maximum_absolute_component = result
        .values
        .iter()
        .flatten()
        .map(|v| v.abs())
        .fold(0.0, f64::max);
    result.augmentation = Some(aug);
    Ok(())
}

fn uspp_error(e: impl std::fmt::Display) -> ScfError {
    ScfError::Numerical(format!("USPP forces: {e}"))
}

/// One Cartesian vector per atom (Ha/Bohr).
type AtomVectors = Vec<[f64; 3]>;

/// USPP-S4a (ADR 0067 decision 9, design 8.1): the generalized nonlocal +
/// overlap force and the augmentation force of an ultrasoft / PAW state,
/// `(nonlocal, augmentation)` in input atom order.
///
/// Every quantity is formed from the delivered state itself (orbitals,
/// occupations, eigenvalues and the total dense density `n = ~n + n_aug`):
/// - one pass over the k blocks (MPI-DERIV, global block order) forms the
///   occupancy `rho^s_ab` and the products of `dft_physics::uspp::derivatives`;
/// - `V_eff^s(G) = V_loc(G) + V_H[n](G) + V_xc^s[n + n_c](G)` on the dense
///   sphere, with the SCF's conventions (`V_loc(0)` the alpha Z term,
///   `V_H(0) = 0`); a constant shift of `V_eff` cancels between `D^eff` and
///   the eigenvalues, as long as both carry the same zero mode;
/// - `D^eff,s = D^0 + Omega sum_G Re(conj(V^s) Q) (+ D^PAW,s[rho])`, the PAW
///   one-centre derivative from the same `refscf::paw::PawState` evaluation
///   as the SCF;
/// - `F^nl+S = -2 sum (D^eff A - q E)` and `F^aug = -sum rho g`.
///
/// Every rank evaluates the dense-sphere terms on the whole sphere (no G
/// distribution), so the result is the same for any rank count up to the
/// exactly copied block records.
#[allow(clippy::too_many_arguments)]
fn augmented_forces(
    state: &ForceState<'_>,
    species: &[Species<'_>],
    blocks: &[DerivativeBlock<'_>],
    per_atom: &[Option<&dft_physics::stress::ProjectorRadialTables>],
    density_basis: &dft_basis::PlaneWaveBasis,
    dg: &FftGridSpec,
    density_g: &[Complex64],
    densities: &[&Array3<f64>],
    density: &Array3<f64>,
    core_density: Option<&Array3<f64>>,
    fft: &mut FftPlan3d,
) -> Result<(AtomVectors, AtomVectors), ScfError> {
    use dft_physics::uspp::derivatives as d;
    if !matches!(
        state.electronic,
        ElectronicState::Fixed(_) | ElectronicState::Reference(_)
    ) {
        return Err(ScfError::InvalidInput(
            "USPP forces: ultrasoft/PAW states come from the reference drivers only",
        ));
    }
    let (channels, records, occupancy) =
        force_records(state, species, blocks, per_atom, densities.len())?;
    let fields = augmented_fields(
        state,
        species,
        density_basis,
        dg,
        density_g,
        densities,
        density,
        core_density,
        fft,
        &occupancy,
        &channels,
    )?;
    let gradients = fields
        .potentials
        .iter()
        .map(|v| fields.tables.potential_integral_gradients(v))
        .collect::<Result<Vec<_>, _>>()
        .map_err(uspp_error)?;
    let nonlocal = d::nonlocal_forces(&channels, &records, &fields.couplings, &fields.q)
        .map_err(uspp_error)?;
    let augmentation = d::augmentation_forces(&gradients, &occupancy).map_err(uspp_error)?;
    Ok((nonlocal, augmentation))
}

/// The per-k projector records of an ultrasoft / PAW force pass summed per
/// spin channel in global block order (MPI-DERIV), and the summed occupancy
/// `rho^s[atom]` (input atom order), group-averaged with a symmetry list
/// ([`symmetrized_occupancy`]). Returns `(channels, records, occupancy)`.
fn force_records(
    state: &ForceState<'_>,
    species: &[Species<'_>],
    blocks: &[DerivativeBlock<'_>],
    per_atom: &[Option<&dft_physics::stress::ProjectorRadialTables>],
    spins: usize,
) -> Result<OccupancyRecords, ScfError> {
    use dft_physics::uspp::derivatives as d;
    let volume = state.cell.volume_bohr3();
    if spins == 0 || blocks.is_empty() || !blocks.len().is_multiple_of(spins) {
        return Err(ScfError::InvalidInput("USPP forces: spin block layout"));
    }
    let per_channel = blocks.len() / spins;
    let eigenvalues = state.electronic.eigenvalues();
    if eigenvalues.len() != blocks.len() {
        return Err(ScfError::InvalidInput("USPP forces: eigenvalue blocks"));
    }
    let channels = d::atom_channels(species);
    let len = d::record_len(&channels);
    let mut records = vec![vec![0.; len]; spins];
    let mut index = 0;
    accumulate_blocks(
        blocks,
        len,
        |(point, orbitals, occupations), out| {
            let b = blocks
                .iter()
                .position(|b| std::ptr::eq(b.1, *orbitals))
                .ok_or(ScfError::InvalidInput("USPP forces: block lookup"))?;
            let eps = eigenvalues[b];
            if eps.len() != occupations.len() {
                return Err(ScfError::InvalidInput("USPP forces: eigenvalue count"));
            }
            let basis = state.options.basis(state.cell, point.fractional, 1.0)?;
            let weights: Vec<_> = occupations.iter().map(|f| f * point.weight).collect();
            d::projector_record(
                &basis, volume, species, per_atom, orbitals, &weights, eps, out,
            )
            .map_err(uspp_error)
        },
        |part| {
            let s = index / per_channel;
            for (sum, v) in records[s].iter_mut().zip(part) {
                *sum += v;
            }
            index += 1;
        },
    )?;
    let occupancy = records
        .iter()
        .map(|r| d::record_occupancy(&channels, r))
        .collect::<Result<Vec<_>, _>>()
        .map_err(uspp_error)?;
    let occupancy = symmetrized_occupancy(state, &channels, occupancy)?;
    Ok((channels, records, occupancy))
}

/// `(channels, records, occupancy)` of [`force_records`].
type OccupancyRecords = (Vec<usize>, Vec<Vec<f64>>, Vec<Vec<Vec<f64>>>);

/// Spec section 11 diagnostic: the occupancy `rho^s_ij[atom]` (input atom
/// order) that the force pass of this state uses: the delivered orbitals'
/// k-summed becsum, group-averaged with a symmetry list. The gate tests
/// compare it between a reduced-mesh symmetry run and the full mesh. Runs
/// the same preconditions as [`forces`].
#[doc(hidden)]
pub fn augmented_occupancy(state: &ForceState<'_>) -> Result<Vec<Vec<Vec<f64>>>, ScfError> {
    validate(state)?;
    if !crate::refscf::uspp::active(state.potentials)? {
        return Err(ScfError::InvalidInput(
            "augmented occupancy: no ultrasoft or PAW species",
        ));
    }
    let spins = state.electronic.densities()?.len();
    let blocks = state.electronic.blocks();
    let positions: Vec<_> = state
        .atoms
        .iter()
        .map(|a| {
            state
                .cell
                .fractional_to_cartesian_bohr(a.fractional_position.map(|x| x.rem_euclid(1.0)))
        })
        .collect();
    let species: Vec<_> = state
        .atoms
        .iter()
        .zip(&positions)
        .map(|(a, p)| {
            let potential = state
                .potentials
                .iter()
                .find(|s| s.label == a.species)
                .ok_or(ScfError::InvalidInput("forces.species: missing potential"))?
                .potential;
            Ok(Species {
                potential,
                positions_bohr: std::slice::from_ref(p),
            })
        })
        .collect::<Result<_, ScfError>>()?;
    let tables = projector_tables(state, &species, blocks.len(), false)?;
    let per_atom = tables_per_atom(&species, &tables);
    Ok(force_records(state, &species, &blocks, &per_atom, spins)?.2)
}

/// Spec section 11: with a symmetry list, the irreducible-k occupancy
/// `rho^s[atom]` (input atom order) becomes its Wigner-D group average, the
/// becsum the SCF itself used for `n_aug` and `D^PAW` (`refscf::uspp::augment`).
/// `D^PAW[rho]` and the augmentation force and stress terms then see the
/// full-star occupancy; the per-k records of the nonlocal-plus-overlap terms
/// stay irreducible and are symmetrized with the assembled force or stress.
/// Without symmetry the occupancy is returned unchanged (bit-identical).
pub(crate) fn symmetrized_occupancy(
    state: &ForceState<'_>,
    channels: &[usize],
    occupancy: Vec<Vec<Vec<f64>>>,
) -> Result<Vec<Vec<Vec<f64>>>, ScfError> {
    if state.symmetry.is_empty() {
        return Ok(occupancy);
    }
    let Some(symmetrizer) = crate::refscf::uspp::derivative_symmetrizer(
        state.cell,
        state.atoms,
        state.potentials,
        state.symmetry,
    )?
    else {
        return Ok(occupancy);
    };
    occupancy
        .into_iter()
        .map(|channel| {
            let packed = dft_physics::uspp::pack_blocks(&channel);
            if packed.len() != symmetrizer.packed_len() {
                return Err(ScfError::InvalidInput(
                    "USPP/PAW symmetry: derivative becsum layout",
                ));
            }
            let averaged = symmetrizer
                .symmetrize(&packed)
                .map_err(|e| ScfError::Numerical(format!("USPP/PAW symmetry: {e}")))?;
            dft_physics::uspp::unpack_blocks(channels, &averaged).map_err(uspp_error)
        })
        .collect()
}

/// The fields of an ultrasoft / PAW derivative pass (USPP-S4a forces,
/// USPP-S4b stress), formed from the delivered state.
pub(crate) struct AugmentedFields {
    /// `D^eff,s[atom]` (Ha, channel space, row-major), PAW included.
    pub(crate) couplings: Vec<Vec<Vec<f64>>>,
    /// Overlap blocks `q[atom]`.
    pub(crate) q: Vec<Vec<f64>>,
    /// `V_eff^s(G)` on the dense sphere (density-basis order).
    pub(crate) potentials: Vec<Vec<Complex64>>,
    /// Cartesian G of the dense sphere (density-basis order).
    pub(crate) gvectors: Vec<[f64; 3]>,
    pub(crate) tables: dft_physics::uspp::AugmentationTables,
}

/// `V_eff^s(G) = V_loc(G) + V_H[n](G) + V_xc^s[n + n_c](G)` on the dense
/// sphere (SCF conventions: `V_loc(0)` the alpha Z term, `V_H(0) = 0`) and
/// `D^eff,s = D^0 + Omega sum_G Re(conj(V^s) Q) (+ D^PAW,s[rho])` for the
/// summed occupancy `occupancy[s][atom]` (see [`augmented_forces`]).
/// Collective only through the PAW preparation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn augmented_fields(
    state: &ForceState<'_>,
    species: &[Species<'_>],
    density_basis: &dft_basis::PlaneWaveBasis,
    dg: &FftGridSpec,
    density_g: &[Complex64],
    densities: &[&Array3<f64>],
    density: &Array3<f64>,
    core_density: Option<&Array3<f64>>,
    fft: &mut FftPlan3d,
    occupancy: &[Vec<Vec<f64>>],
    channels: &[usize],
) -> Result<AugmentedFields, ScfError> {
    use dft_physics::uspp::{AugmentationTables, derivatives as d};
    let volume = state.cell.volume_bohr3();
    let spins = densities.len();
    // V_eff^s(G) on the dense sphere (density-basis order).
    let dims: [usize; 3] = density
        .shape()
        .try_into()
        .map_err(|_| ScfError::InvalidInput("USPP forces: density shape"))?;
    let ion = dft_physics::hamiltonian::ionic_local(density_basis, volume, species)?;
    let hartree: Vec<Complex64> = density_basis
        .vectors()
        .iter()
        .zip(density_g)
        .map(|(g, n)| {
            if g.miller == [0; 3] {
                Complex64::default()
            } else {
                n * (4.0 * std::f64::consts::PI / g.norm_squared)
            }
        })
        .collect();
    let xc: Vec<Array3<f64>> = if spins == 1 {
        let mut scratch = Array3::zeros(dims);
        vec![
            state
                .options
                .evaluate_xc_for_derivatives(
                    density,
                    core_density,
                    &mut scratch,
                    state.cell,
                    fft,
                    state.density_floor,
                    false,
                )?
                .0
                .potential,
        ]
    } else {
        use dft_physics::spin::{SpinFunctional, SpinXc, SpinXcResponse};
        if state.density_floor.is_some() {
            return Err(ScfError::InvalidInput(
                "forces.spin: density floor unavailable",
            ));
        }
        let kind = match state.options.functional {
            crate::Functional::LdaPw => SpinFunctional::LdaPw,
            crate::Functional::Pbe => SpinFunctional::Pbe,
            _ => {
                return Err(ScfError::InvalidInput(
                    "forces.spin: polarized PZ unavailable",
                ));
            }
        };
        let mut xc = SpinXc::new(kind, state.cell, dims)?;
        let mut out = SpinXcResponse::new(dims);
        xc.evaluate_with_core(
            &[densities[0].clone(), densities[1].clone()],
            core_density,
            &mut out,
        )?;
        out.potentials.to_vec()
    };
    let gvectors: Vec<[f64; 3]> = density_basis
        .vectors()
        .iter()
        .map(|g| g.cartesian)
        .collect();
    let tables = AugmentationTables::new(species, &gvectors, volume).map_err(uspp_error)?;
    let (d0, q) = d::atom_couplings(species).map_err(uspp_error)?;
    let mut reciprocal = Array3::zeros(dims);
    let mut couplings = Vec::with_capacity(spins);
    let mut potentials = Vec::with_capacity(spins);
    for potential in &xc {
        fft.to_reciprocal(&potential.mapv(|x| Complex64::new(x, 0.0)), &mut reciprocal)?;
        let vxc = dg.gather(&reciprocal)?;
        let v: Vec<Complex64> = ion
            .iter()
            .zip(&hartree)
            .zip(&vxc)
            .map(|((a, b), c)| a + b + c)
            .collect();
        let integrals = tables.potential_integrals(&v).map_err(uspp_error)?;
        couplings.push(
            d0.iter()
                .zip(&integrals)
                .map(|(d, v)| d.iter().zip(v).map(|(a, b)| a + b).collect::<Vec<f64>>())
                .collect::<Vec<_>>(),
        );
        potentials.push(v);
    }
    if crate::refscf::uspp::paw_active(state.potentials) {
        let rank =
            crate::parallel::SharedComm::active().map_or(0, |c| dft_mpi::Collective::rank(&c));
        let mut paw = crate::refscf::paw::PawState::new(
            species,
            state.options.functional,
            spins,
            channels,
            rank,
        )?
        .ok_or(ScfError::InvalidInput("USPP forces: PAW state"))?;
        paw.rho_in = occupancy.to_vec();
        match crate::parallel::SharedComm::active() {
            Some(comm) => paw.prepare(&comm)?,
            None => paw.prepare(&crate::refscf::metric::Serial)?,
        }
        for (s, channel) in couplings.iter_mut().enumerate() {
            for (atom, block) in channel.iter_mut().enumerate() {
                for (a, b) in block.iter_mut().zip(paw.d_paw(s, atom)) {
                    *a += b;
                }
            }
        }
    }
    Ok(AugmentedFields {
        couplings,
        q,
        potentials,
        gvectors,
        tables,
    })
}

fn evaluate_solvation_forces<K: dft_mpi::Collective>(
    comm: &K,
    cell: &Cell,
    dims: [usize; 3],
    density: &Array3<f64>,
    ions: &[dft_physics::solvation::IonicPseudoCharge],
    config: &crate::model::SolvationConfig,
) -> Result<Vec<[f64; 3]>, ScfError> {
    config.validate()?;
    let mut ws = dft_physics::solvation::SolvationWorkspace::new(cell, dims, comm)?;
    let indices = ws.owned_real_grid_indices();
    let full: Vec<f64> = density.iter().copied().collect();
    let density_planes: Vec<f64> = indices.iter().map(|&idx| full[idx]).collect();
    let mut solver_cfg = config.solver;
    solver_cfg.tolerance = solver_cfg.tolerance.min(1.0e-11);
    solver_cfg.warm_start = false;
    let eval = ws.evaluate(comm, &density_planes, ions, &config.params, &solver_cfg)?;
    Ok(eval.ionic_forces_ha_bohr)
}

/// Total forces of the symmetrized terms and the force record.
#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble(
    validated: Validated,
    ewald: Vec<[f64; 3]>,
    local: Vec<[f64; 3]>,
    nonlocal: Vec<[f64; 3]>,
    core: Vec<[f64; 3]>,
    solvation: Option<Vec<[f64; 3]>>,
    embedding: Option<Vec<[f64; 3]>>,
    mm_forces: Option<Vec<[f64; 3]>>,
    band_passes: usize,
    timings: Vec<(&'static str, f64)>,
    start: std::time::Instant,
) -> Result<ForceResult, ScfError> {
    assemble_with_pulay(
        validated,
        ewald,
        local,
        nonlocal,
        core,
        solvation,
        embedding,
        mm_forces,
        None,
        band_passes,
        timings,
        start,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble_with_pulay(
    validated: Validated,
    ewald: Vec<[f64; 3]>,
    local: Vec<[f64; 3]>,
    nonlocal: Vec<[f64; 3]>,
    core: Vec<[f64; 3]>,
    solvation: Option<Vec<[f64; 3]>>,
    embedding: Option<Vec<[f64; 3]>>,
    mm_forces: Option<Vec<[f64; 3]>>,
    pulay: Option<Vec<[f64; 3]>>,
    band_passes: usize,
    timings: Vec<(&'static str, f64)>,
    start: std::time::Instant,
) -> Result<ForceResult, ScfError> {
    let Validated {
        verification,
        ledger,
        quantity,
    } = validated;
    if let Some(s) = &solvation
        && s.len() != ewald.len()
    {
        return Err(ScfError::InvalidInput("forces.solvation: atom count"));
    }
    if let Some(e) = &embedding
        && e.len() != ewald.len()
    {
        return Err(ScfError::InvalidInput("forces.embedding: atom count"));
    }
    if let Some(p) = &pulay
        && p.len() != ewald.len()
    {
        return Err(ScfError::InvalidInput("forces.pulay: atom count"));
    }
    if let Some(mm) = &mm_forces
        && mm.iter().flatten().any(|f| !f.is_finite())
    {
        return Err(ScfError::NonFinite);
    }
    let values: Vec<[f64; 3]> = (0..ewald.len())
        .map(|i| {
            std::array::from_fn(|a| {
                let mut total = ewald[i][a] + local[i][a] + nonlocal[i][a] + core[i][a];
                if let Some(solv) = &solvation {
                    total += solv[i][a];
                }
                if let Some(emb) = &embedding {
                    total += emb[i][a];
                }
                if let Some(p) = &pulay {
                    total += p[i][a];
                }
                total
            })
        })
        .collect();
    if values.iter().flatten().any(|f| !f.is_finite()) {
        return Err(ScfError::NonFinite);
    }
    let net_force: [f64; 3] = std::array::from_fn(|a| values.iter().map(|f| f[a]).sum());
    if net_force.iter().any(|f| !f.is_finite()) {
        return Err(ScfError::NonFinite);
    }
    let maximum_absolute_component = values.iter().flatten().map(|v| v.abs()).fold(0.0, f64::max);
    Ok(ForceResult {
        verification,
        ledger,
        units: "Ha/Bohr",
        quantity,
        values,
        ewald,
        local,
        nonlocal,
        core,
        solvation,
        embedding,
        mm_forces,
        pulay,
        augmentation: None,
        hubbard: None,
        net_force,
        maximum_absolute_component,
        elapsed: start.elapsed(),
        band_passes,
        timings,
    })
}

/// GD1: projector radial tables (values and, with `slopes`, q derivatives)
/// per distinct potential of `species`, in first-appearance order, when the
/// derivative pass has two or more k blocks; otherwise empty (the kernel uses the quadrature). The range covers
/// |k+G| <= 1.1 sqrt(2 E_cut) + 0.05 Bohr^-1 (a strained frozen-Miller set
/// may exceed it; such rows fall back to the quadrature). Node values are the
/// quadrature itself; (channel, node) units are split into contiguous rank
/// blocks of an active communicator and shared by one allgatherv, so the
/// tables are bit-identical for any rank count.
pub(crate) fn projector_tables(
    state: &ForceState<'_>,
    species: &[Species<'_>],
    blocks: usize,
    slopes: bool,
) -> Result<Vec<(usize, dft_physics::stress::ProjectorRadialTables)>, ScfError> {
    use dft_upf::radial::{
        RADIAL_TABLE_POINTS as POINTS, RADIAL_TABLE_STEP as STEP, RadialTransformTable,
    };
    if blocks < 2 {
        return Ok(Vec::new());
    }
    let q_max = 1.1 * (2.0 * state.options.cutoff_hartree).sqrt() + 0.05;
    let nodes = RadialTransformTable::nodes(q_max, STEP, POINTS)
        .map_err(|e| ScfError::Numerical(e.to_string()))?;
    let mut potentials: Vec<&dft_upf::Pseudopotential> = Vec::new();
    for s in species {
        if !potentials.iter().any(|p| std::ptr::eq(*p, s.potential)) {
            potentials.push(s.potential);
        }
    }
    // (potential, projector, slope?)
    let mut channels: Vec<(usize, usize, bool)> = Vec::new();
    for (p, pp) in potentials.iter().enumerate() {
        for i in 0..pp.projectors().len() {
            channels.push((p, i, false));
            if slopes {
                channels.push((p, i, true));
            }
        }
    }
    let total = channels.len() * nodes;
    let comm = crate::parallel::SharedComm::active();
    let (rank, size) = comm.as_ref().map_or((0, 1), |c| {
        (dft_mpi::Collective::rank(c), dft_mpi::Collective::size(c))
    });
    // Contiguous unit blocks per rank, one allgatherv: every value is the
    // quadrature of exactly one rank, copied unchanged to all ranks.
    let counts = dft_mpi::block_counts(total, size);
    let first = dft_mpi::block_displacements(&counts)[rank];
    let mut local = vec![0.0; 1 + counts[rank]];
    for (slot, u) in local[1..].iter_mut().zip(first..first + counts[rank]) {
        let ((p, i, slope), n) = (channels[u / nodes], u % nodes);
        let q = n as f64 * STEP;
        let value = if slope {
            dft_physics::stress::projector_transform_slope(potentials[p], i, q)
                .map_err(|e| e.to_string())
        } else {
            potentials[p]
                .projector_transform(i, q)
                .map_err(|e| e.to_string())
        };
        match value {
            Ok(v) => *slot = v,
            Err(_) => {
                local[0] = 1.0;
                break;
            }
        }
    }
    let values = if let Some(comm) = &comm {
        let counts: Vec<_> = counts.iter().map(|c| 1 + c).collect();
        let mut all = vec![0.0; counts.iter().sum()];
        dft_mpi::Collective::allgatherv_f64(comm, &local, &counts, &mut all)
            .map_err(|e| ScfError::Numerical(format!("derivative radial tables: {e}")))?;
        let mut values = Vec::with_capacity(total);
        let mut at = 0;
        for count in counts {
            if all[at] != 0.0 {
                local[0] = 1.0;
            }
            values.extend_from_slice(&all[at + 1..at + count]);
            at += count;
        }
        values
    } else {
        local[1..].to_vec()
    };
    if local[0] != 0.0 {
        return Err(ScfError::Numerical(
            "derivative radial tables: quadrature failed".into(),
        ));
    }
    let mut out: Vec<(usize, dft_physics::stress::ProjectorRadialTables)> = potentials
        .iter()
        .map(|pp| {
            (
                *pp as *const _ as usize,
                dft_physics::stress::ProjectorRadialTables {
                    value: Vec::new(),
                    slope: Vec::new(),
                },
            )
        })
        .collect();
    for (c, &(p, i, slope)) in channels.iter().enumerate() {
        let l = potentials[p].projectors()[i].l();
        // The slope of an l transform has the opposite parity.
        let table = RadialTransformTable::from_nodes(
            if slope { l + 1 } else { l },
            q_max,
            STEP,
            POINTS,
            values[c * nodes..(c + 1) * nodes].to_vec(),
        )
        .map_err(|e| ScfError::Numerical(e.to_string()))?;
        if slope {
            out[p].1.slope.push(table);
        } else {
            out[p].1.value.push(table);
        }
    }
    Ok(out)
}

/// GD1: the local and core radial transforms (and with `slopes` their q
/// derivatives) on every distinct nonzero |G| of the density sphere, for each
/// distinct potential, evaluated once per derivative pass with hoisted
/// integrands (`dft_physics::radial_shells::ShellEvaluator`, every value
/// bit-identical to the former per-shell expression). With an active
/// communicator the (potential, function, shell) units are split into
/// contiguous rank blocks and combined by one allgatherv, so every rank holds
/// the identical values for any rank count. Always `Some` since CL1 (the
/// per-shell rollback `DERIV_SHELLS=off` was retired); the `Option` matches
/// the kernels' interface, where `None` evaluates every shell in place.
#[doc(hidden)]
pub fn shell_values(
    species: &[Species<'_>],
    density_basis: &dft_basis::PlaneWaveBasis,
    volume: f64,
    slopes: bool,
) -> Result<Option<dft_physics::radial_shells::RadialShellValues>, ScfError> {
    use dft_mpi::Collective;
    use dft_physics::radial_shells::{RadialShellValues, ShellEvaluator, ShellKind};
    let mut potentials: Vec<&dft_upf::Pseudopotential> = Vec::new();
    for s in species {
        if !potentials.iter().any(|p| std::ptr::eq(*p, s.potential)) {
            potentials.push(s.potential);
        }
    }
    let mut seen = std::collections::HashSet::new();
    let shells: Vec<f64> = density_basis
        .vectors()
        .iter()
        .filter(|g| g.miller != [0; 3])
        .map(|g| g.norm_squared.sqrt())
        .filter(|q| seen.insert(q.to_bits()))
        .collect();
    let mut units: Vec<(usize, ShellKind)> = Vec::new();
    for (p, pp) in potentials.iter().enumerate() {
        units.push((p, ShellKind::LocalValue));
        if slopes {
            units.push((p, ShellKind::LocalSlope));
        }
        if pp.core_density().is_some() {
            units.push((p, ShellKind::CoreValue));
            if slopes {
                units.push((p, ShellKind::CoreSlope));
            }
        }
    }
    // GD2: tables only when they need fewer quadratures than the shells
    // (node count below the distinct-|G| count; small or symmetric cells
    // keep the exact per-shell values).
    if dft_numerics::switches::on(dft_numerics::switches::Id::DERIV_SHELL_TABLES)
        && let Some(q_max) = shells.iter().copied().reduce(f64::max)
        && dft_upf::radial::RadialTransformTable::nodes(
            q_max,
            dft_upf::radial::RADIAL_TABLE_STEP,
            dft_upf::radial::RADIAL_TABLE_POINTS,
        )
        .is_ok_and(|nodes| nodes < shells.len())
    {
        return tabulated_shell_values(&potentials, &units, &shells, volume);
    }
    let total = units.len() * shells.len();
    let comm = crate::parallel::SharedComm::active();
    let (rank, size) = comm.as_ref().map_or((0, 1), |c| (c.rank(), c.size()));
    let counts = dft_mpi::block_counts(total, size);
    let first = dft_mpi::block_displacements(&counts)[rank];
    let mut local = vec![0.0; 1 + counts[rank]];
    let mut evaluators: Vec<Option<ShellEvaluator<'_>>> = potentials.iter().map(|_| None).collect();
    for (slot, u) in local[1..].iter_mut().zip(first..first + counts[rank]) {
        let ((p, kind), q) = (units[u / shells.len()], shells[u % shells.len()]);
        if evaluators[p].is_none() {
            // A failure is reported through the status value, never by an
            // early return that would leave the other ranks in the gather.
            match ShellEvaluator::new(potentials[p], volume) {
                Ok(e) => evaluators[p] = Some(e),
                Err(_) => {
                    local[0] = 1.0;
                    break;
                }
            }
        }
        match evaluators[p].as_mut().expect("evaluator").eval(kind, q) {
            Ok(Some(v)) => *slot = v,
            _ => {
                local[0] = 1.0;
                break;
            }
        }
    }
    let all = if let Some(comm) = &comm {
        let counts: Vec<_> = counts.iter().map(|c| 1 + c).collect();
        let mut all = vec![0.0; counts.iter().sum()];
        comm.allgatherv_f64(&local, &counts, &mut all)
            .map_err(|e| ScfError::Numerical(format!("derivative shell gather: {e}")))?;
        let mut values = Vec::with_capacity(total);
        let mut at = 0;
        for count in counts {
            if all[at] != 0.0 {
                // A failing shell is recomputed (and reported) by the kernels.
                return Ok(None);
            }
            values.extend_from_slice(&all[at + 1..at + count]);
            at += count;
        }
        values
    } else {
        if local[0] != 0.0 {
            return Ok(None);
        }
        local.split_off(1)
    };
    let mut out = RadialShellValues::default();
    for (u, v) in all.into_iter().enumerate() {
        let ((p, kind), q) = (units[u / shells.len()], shells[u % shells.len()]);
        out.insert(potentials[p], kind, q, v);
    }
    Ok(Some(out))
}

/// GD2 (`DERIV_SHELL_TABLES`): the shell values of [`shell_values`] from one
/// uniform radial table per (potential, function) instead of one quadrature
/// per distinct |G|. The table holds the q-dependent radial integral alone
/// (`ShellEvaluator::integral`: the short-range local part without the
/// analytic Gaussian-Coulomb term, the core integral without its factors) on
/// the GK14 nodes q_i = i h (h 0.005 Bohr^-1, 8-point Lagrange, parity of j0
/// or j1), up to the largest shell; each shell value is
/// `ShellEvaluator::finish` of the interpolated integral, so only the smooth
/// integral is interpolated. Node values are the exact quadrature, split over
/// the ranks in contiguous blocks and shared by one allgatherv (bit-identical
/// for every rank count); every rank then interpolates all shells. Rounding
/// class against the per-shell quadrature. `None` on any failure, as
/// [`shell_values`] (the kernels then evaluate the shells themselves).
fn tabulated_shell_values<'p>(
    potentials: &[&'p dft_upf::Pseudopotential],
    units: &[(usize, dft_physics::radial_shells::ShellKind)],
    shells: &[f64],
    volume: f64,
) -> Result<Option<dft_physics::radial_shells::RadialShellValues>, ScfError> {
    use dft_mpi::Collective;
    use dft_physics::radial_shells::{RadialShellValues, ShellEvaluator, ShellKind};
    use dft_upf::radial::{
        RADIAL_TABLE_POINTS as POINTS, RADIAL_TABLE_STEP as STEP, RadialTransformTable,
    };
    let mut out = RadialShellValues::default();
    let Some(q_max) = shells.iter().copied().reduce(f64::max) else {
        return Ok(Some(out));
    };
    let nodes = RadialTransformTable::nodes(q_max, STEP, POINTS)
        .map_err(|e| ScfError::Numerical(e.to_string()))?;
    let total = units.len() * nodes;
    let comm = crate::parallel::SharedComm::active();
    let (rank, size) = comm.as_ref().map_or((0, 1), |c| (c.rank(), c.size()));
    let counts = dft_mpi::block_counts(total, size);
    let first = dft_mpi::block_displacements(&counts)[rank];
    let mut local = vec![0.0; 1 + counts[rank]];
    let mut evaluators: Vec<Option<ShellEvaluator<'p>>> = potentials.iter().map(|_| None).collect();
    let evaluator = |p: usize, evaluators: &mut [Option<ShellEvaluator<'p>>]| {
        if evaluators[p].is_none() {
            evaluators[p] = ShellEvaluator::new(potentials[p], volume).ok();
        }
        evaluators[p].is_some()
    };
    for (slot, u) in local[1..].iter_mut().zip(first..first + counts[rank]) {
        let ((p, kind), i) = (units[u / nodes], u % nodes);
        // A failure is reported through the status value, never by an early
        // return that would leave the other ranks in the gather.
        if !evaluator(p, &mut evaluators) {
            local[0] = 1.0;
            break;
        }
        match evaluators[p]
            .as_mut()
            .expect("evaluator")
            .integral(kind, i as f64 * STEP)
        {
            Ok(Some(v)) if v.is_finite() => *slot = v,
            _ => {
                local[0] = 1.0;
                break;
            }
        }
    }
    let values = if let Some(comm) = &comm {
        let counts: Vec<_> = counts.iter().map(|c| 1 + c).collect();
        let mut all = vec![0.0; counts.iter().sum()];
        comm.allgatherv_f64(&local, &counts, &mut all)
            .map_err(|e| ScfError::Numerical(format!("derivative shell table gather: {e}")))?;
        let mut values = Vec::with_capacity(total);
        let mut at = 0;
        for count in counts {
            if all[at] != 0.0 {
                return Ok(None);
            }
            values.extend_from_slice(&all[at + 1..at + count]);
            at += count;
        }
        values
    } else {
        if local[0] != 0.0 {
            return Ok(None);
        }
        local.split_off(1)
    };
    for (c, &(p, kind)) in units.iter().enumerate() {
        let parity = match kind {
            ShellKind::LocalValue | ShellKind::CoreValue => 0,
            ShellKind::LocalSlope | ShellKind::CoreSlope => 1,
        };
        let Ok(table) = RadialTransformTable::from_nodes(
            parity,
            q_max,
            STEP,
            POINTS,
            values[c * nodes..(c + 1) * nodes].to_vec(),
        ) else {
            return Ok(None);
        };
        if !evaluator(p, &mut evaluators) {
            return Ok(None);
        }
        let e = evaluators[p].as_mut().expect("evaluator");
        for &q in shells {
            let value = match table.eval(q) {
                Some(integral) => e.finish(kind, q, integral),
                None => match e.eval(kind, q) {
                    Ok(Some(v)) => Ok(v),
                    _ => return Ok(None),
                },
            };
            match value {
                Ok(v) if v.is_finite() => out.insert(potentials[p], kind, q, v),
                _ => return Ok(None),
            }
        }
    }
    Ok(Some(out))
}

/// Per-entry view of [`projector_tables`] for a species list.
pub(crate) fn tables_per_atom<'t>(
    species: &[Species<'_>],
    tables: &'t [(usize, dft_physics::stress::ProjectorRadialTables)],
) -> Vec<Option<&'t dft_physics::stress::ProjectorRadialTables>> {
    species
        .iter()
        .map(|s| {
            let id = s.potential as *const _ as usize;
            tables.iter().find(|t| t.0 == id).map(|t| &t.1)
        })
        .collect()
}

/// Shared preconditions of every derivative (forces and frozen stress): the
/// independent setup identity, the certificate or passed verification, the
/// strict tolerance caps, complete state arrays and the complete active
/// ledger. Computes no derivative.
pub(crate) fn validate(state: &ForceState<'_>) -> Result<Validated, ScfError> {
    // USPP-S4a/S4b: ultrasoft / PAW forces and stress (rows `uspp_overlap`,
    // `uspp_augmentation`, `paw_one_center`) are available on the states of
    // the reference drivers.
    let augmented = crate::refscf::uspp::active(state.potentials)?;
    let paw_species = crate::refscf::uspp::paw_active(state.potentials);
    if augmented
        && !matches!(
            state.electronic,
            ElectronicState::Fixed(_) | ElectronicState::Reference(_)
        )
    {
        return Err(ScfError::InvalidInput(
            "observables.forces: ultrasoft/PAW states come from the reference drivers only",
        ));
    }
    // USPP/PAW symmetry guard (docs/roadmap/uspp-paw-symmetry-spec.md,
    // sections 7 and 11): forces and stress of an augmented state with a
    // symmetry list are available only for the validated scope, an
    // unpolarized fixed-occupation k-driver state on a single density grid.
    // There the derivative pass replaces the irreducible-k occupancy by its
    // Wigner-D group average (`symmetrized_occupancy`) before `D^PAW` and the
    // augmentation terms use it. Every other augmented state with symmetry
    // (collinear spin, Fermi-Dirac, the dual grid) fails closed.
    if augmented
        && !state.symmetry.is_empty()
        && (!matches!(state.electronic, ElectronicState::Fixed(_))
            || state.options.dual_grid_active())
    {
        return Err(ScfError::InvalidInput(
            "USPP/PAW: forces and stress with crystal symmetry are validated only for unpolarized fixed-occupation runs on a single density grid (no collinear spin, Fermi-Dirac occupations or dual grid); set symmetry.mode = \"off\"",
        ));
    }
    // Dual-grid forces use the dense density sphere (`density_sphere`) for
    // local/core (and augmentation) terms and the smooth wavefunction sphere
    // for nonlocal terms; a norm-conserving dual-grid stress stays gated in
    // `stress::preconditions` (USPP/PAW dual-grid stress: USPP-S4b).
    if let ElectronicState::Fixed(r) = &state.electronic
        && !r.orbitals_delivered()
    {
        return Err(ScfError::InvalidInput(
            "forces need the delivered orbitals: call ScfResult::materialize_orbitals",
        ));
    }
    if let ElectronicState::Reference(r) = &state.electronic
        && !r.orbitals_delivered()
    {
        return Err(ScfError::InvalidInput(
            "forces need the delivered orbitals: call electronic::Run::materialize_orbitals",
        ));
    }
    let crystal_density = match &state.electronic {
        ElectronicState::Fixed(r) => r.crystal_density_group,
        ElectronicState::FiniteTemperature(r) => r.state.crystal_density_group,
        ElectronicState::Collinear(_) | ElectronicState::Reference(_) => false,
    };
    if state.options.crystal_density_group || crystal_density {
        return Err(ScfError::InvalidInput(
            "symmetry.density_group=crystal does not support forces or stress",
        ));
    }
    if state.options.local_mesh != crate::LocalMesh::Baandi
        || state.options.radial_even_rule != crate::RadialEvenRule::Simpson3_8
    {
        return Err(ScfError::InvalidInput(
            "research pseudo conventions do not support analytic derivatives",
        ));
    }

    use crate::force_identity::{ModelDescription, OccupationIdentity};
    let (identity, policy, density, points) = match &state.electronic {
        ElectronicState::Fixed(r) => (
            &r.force_identity,
            OccupationIdentity::new(
                &vec![
                    r.occupations.as_slice();
                    if r.force_identity.reference_delivery && !r.gamma_real_used {
                        r.k_points.len()
                    } else {
                        1
                    }
                ],
                None,
                None,
            ),
            &r.density,
            r.k_points.iter().map(|k| k.point).collect(),
        ),
        ElectronicState::FiniteTemperature(r) => (
            &r.force_identity,
            OccupationIdentity::new(&[], Some(&r.occupations), None),
            &r.state.density,
            r.state.k_points.iter().map(|k| k.point).collect(),
        ),
        ElectronicState::Collinear(r) => {
            let dft_physics::spin::SpinDensity::Collinear { channels, .. } = &r.density else {
                return Err(ScfError::InvalidInput(
                    "observables.forces.model: spin model mismatch; rerun SCF with the requested model",
                ));
            };
            if r.k_points[0].iter().map(|k| k.point).collect::<Vec<_>>()
                != r.k_points[1].iter().map(|k| k.point).collect::<Vec<_>>()
            {
                return Err(ScfError::InvalidInput(
                    "observables.forces.model: spin k-point mismatch; rerun SCF with the requested model",
                ));
            }
            (
                &r.force_identity,
                OccupationIdentity::new(
                    &[&r.occupations[0], &r.occupations[1]],
                    r.finite_occupations.as_ref(),
                    Some(&r.sector),
                ),
                &channels[0],
                r.k_points[0].iter().map(|k| k.point).collect(),
            )
        }
        ElectronicState::Reference(r) => {
            if r.blocks.is_empty()
                || r.density.is_empty()
                || r.blocks.len() != r.density.len()
                || r.blocks.iter().any(|c| {
                    c.iter()
                        .map(|b| b.point)
                        .ne(r.blocks[0].iter().map(|b| b.point))
                })
            {
                return Err(ScfError::InvalidInput(
                    "observables.forces.model: spin k-point mismatch; rerun SCF with the requested model",
                ));
            }
            (
                &r.force_identity,
                r.occupation_identity(),
                &r.density[0],
                state.electronic.points(),
            )
        }
    };
    let dims: [usize; 3] = density
        .shape()
        .try_into()
        .map_err(|_| ScfError::InvalidInput("observables.forces.model: invalid grid; rerun SCF"))?;
    let mut model = ModelDescription::new(
        state.cell,
        state.atoms,
        state.potentials,
        state.options,
        dims,
        points,
    );
    model.floor = state.density_floor;
    model.symmetry = state.symmetry.to_vec();
    if !identity.matches(&model, &policy) || state.options.grid_override.is_some_and(|g| g != dims)
    {
        return Err(ScfError::InvalidInput(
            "observables.forces.model: model or occupation policy differs from the certified state; use its original model or rerun SCF with the requested model",
        ));
    }

    // ADR 0043: a standard state with a passed fixed-point verification counts
    // as certified; an unverified standard state is rejected as before.
    let verified = match &state.electronic {
        ElectronicState::Fixed(r) => {
            r.standard.is_some() && r.verification.as_ref().is_some_and(|v| v.passed())
        }
        // ONEPATH-3: spin and Fermi-Dirac states on the standard path.
        ElectronicState::FiniteTemperature(r) => {
            r.converged
                && r.standard.is_some()
                && r.verification.as_ref().is_some_and(|v| v.passed())
        }
        ElectronicState::Collinear(r) => {
            r.converged
                && r.standard.is_some()
                && r.verification.as_ref().is_some_and(|v| v.passed())
        }
        // The reference electronic driver always runs the standard profile.
        ElectronicState::Reference(r) => {
            r.converged
                && state.options.standard.is_some()
                && r.verification.as_ref().is_some_and(|v| v.passed())
        }
    };
    let (certified, standard, quantity) = match &state.electronic {
        ElectronicState::Fixed(r) => (
            verified
                || (r.certified
                    && r.history
                        .last()
                        .and_then(|h| h.fixed_point_certificate.as_ref())
                        .is_some()),
            r.standard.is_some() && !verified,
            "E",
        ),
        ElectronicState::FiniteTemperature(r) => (
            verified || (r.converged && r.certificate.as_ref().is_some_and(|c| c.passed)),
            r.standard.is_some() && !verified,
            "F",
        ),
        ElectronicState::Collinear(r) => {
            let certified = verified
                || (r.converged
                    && if r.finite_occupations.is_some() {
                        r.finite_certificate.as_ref().is_some_and(|c| c.passed)
                    } else {
                        r.certificate.as_ref().is_some_and(|c| c.passed)
                    });
            (
                certified,
                r.standard.is_some() && !verified,
                if r.finite_occupations.is_some() {
                    "F"
                } else {
                    "E"
                },
            )
        }
        // ADR 0043: the passed reference verification is the certificate.
        ElectronicState::Reference(r) => (verified, !verified, r.quantity()),
    };
    let densities = state.electronic.densities()?;
    let blocks = state.electronic.blocks();
    let unverified = match &state.electronic {
        ElectronicState::Fixed(r) => {
            r.force_identity.unverified_delivery
                && state.options.verification == crate::Verification::Off
                && r.standard.is_some()
                && r.verification.is_none()
        }
        ElectronicState::Reference(r) => {
            r.force_identity.unverified_delivery
                && state.options.verification == crate::Verification::Off
                && r.converged
                && r.verification.is_none()
        }
        _ => false,
    };
    if !unverified && ((state.options.standard.is_some() && !verified) || standard) {
        return Err(ScfError::InvalidInput(
            "observables.forces: strict convergence profile required, or a passed fixed-point verification on the standard path; rerun with scf.verify = fixed_point (default) or on the strict reference path (BAANDI_REFERENCE_STRICT=on)",
        ));
    }
    if state.options.density_tolerance > 1e-7
        || state.options.energy_tolerance > 1e-8
        || state.options.eigen_tolerance > 1e-8
    {
        return Err(ScfError::InvalidInput(
            "observables.forces: certificate tolerances exceed strict caps; tighten density<=1e-7 and energy/eigen<=1e-8 Ha",
        ));
    }
    if !certified && !unverified {
        return Err(ScfError::InvalidInput(
            "observables.forces: passing fixed-point certificate required; converge the state",
        ));
    }
    if state.atoms.is_empty()
        || blocks.is_empty()
        || densities[0].is_empty()
        || densities.iter().any(|d| d.shape() != densities[0].shape())
    {
        return Err(ScfError::InvalidInput(
            "observables.forces: incomplete state arrays; use the complete converged electronic state",
        ));
    }
    let (energy, entropy) = match &state.electronic {
        ElectronicState::Fixed(r) => (&r.energy, None),
        ElectronicState::FiniteTemperature(r) => {
            (&r.state.energy, Some(r.thermodynamics.entropy_term_ha))
        }
        ElectronicState::Collinear(r) => (&r.energy, r.thermodynamics.map(|t| t.entropy_term_ha)),
        ElectronicState::Reference(r) => (
            &r.energy,
            r.policy
                .is_finite()
                .then_some(r.thermodynamics.entropy_term_ha),
        ),
    };
    if state.options.embedding.is_some() && !state.symmetry.is_empty() {
        return Err(ScfError::InvalidInput(
            "embedding cannot currently be combined with crystal symmetry; set symmetry.mode = \"off\"",
        ));
    }
    // Intentionally exhaustive: adding an energy/audit field must trigger a
    // force-coverage review instead of silently retaining a partial total.
    let crate::energy::EnergyAudit {
        xc_floor: _,
        hubbard: _,
        paw,
        nlcc,
        solvation,
        embedding,
        kinetic,
        local,
        local_zero_mode: _,
        nonlocal,
        hartree,
        xc,
        ewald,
        band_sum: _,
        double_counting: _,
        band_form: _,
        harris_foulkes: _,
        functional_difference_bound: _,
    } = energy;
    // USPP-S4a: the PAW one-centre energy enters the force through `D^PAW`
    // (row `paw_one_center`); the audit must match the model.
    if paw.is_some() != paw_species {
        return Err(ScfError::InvalidInput(
            "observables.forces: PAW energy audit does not match model configuration",
        ));
    }
    if state.options.solvation.is_some() != solvation.is_some() {
        return Err(ScfError::InvalidInput(
            "observables.forces: solvation energy audit does not match model configuration",
        ));
    }
    if state.options.embedding.is_some() != embedding.is_some() {
        return Err(ScfError::InvalidInput(
            "observables.forces: embedding energy audit does not match model configuration",
        ));
    }
    let grand_canonical = match &state.electronic {
        ElectronicState::Reference(r) => r.policy.fixed_mu().map(|mu_ha| {
            let n_el = r
                .thermodynamics
                .electron_count
                .or_else(|| r.occupations.map(|e| e.electron_count))
                .unwrap_or_else(|| r.channel_electrons.iter().sum());
            (mu_ha, n_el)
        }),
        _ => None,
    };
    let mut ledger = derivative_ledger();
    for entry in &mut ledger {
        entry.energy_ha = Some(match entry.term_id {
            "kinetic" => *kinetic,
            "local" => *local,
            "nonlocal" => *nonlocal,
            "hartree" => *hartree,
            "xc" => *xc,
            "ewald" => *ewald,
            "entropy" => {
                entry.active = entropy.is_some();
                entry.included_in = "correction";
                if grand_canonical.is_some() {
                    entry.reason = "stationary grand potential at fixed mu_e, T";
                }
                -entropy.unwrap_or(0.0)
            }
            "core" => {
                entry.active = nlcc.is_some();
                entry.included_in = "audit_only";
                entry.dependencies.push("xc");
                nlcc.as_ref().map_or(0.0, |c| c.core_potential_integral_ha)
            }
            _ => unreachable!("closed NC ledger"),
        });
    }
    if let Some(s) = solvation {
        ledger.push(DerivativeEntry {
            term_id: "solvation",
            owner: "physics::solvation",
            active: true,
            energy_ha: Some(s.total_ha),
            included_in: "E",
            dependencies: Vec::new(),
            force_available: true,
            stress_available: false,
            reason: "analytic Gaussian ionic solvation force",
        });
    }
    if let Some(e) = embedding {
        ledger.push(DerivativeEntry {
            term_id: "embedding",
            owner: "physics::embedding",
            active: true,
            energy_ha: Some(e.total_ha),
            included_in: "E",
            dependencies: Vec::new(),
            force_available: true,
            stress_available: false,
            reason: "analytic QM/MM Ewald and DFT-CES spectral ionic force",
        });
    }
    if let Some((mu_ha, n_el)) = grand_canonical {
        ledger.push(DerivativeEntry {
            term_id: "chemical_potential",
            owner: "engine::occupations",
            active: true,
            energy_ha: Some(-mu_ha * n_el),
            included_in: "correction",
            dependencies: Vec::new(),
            force_available: true,
            stress_available: false,
            reason: "stationary grand potential at fixed mu_e, T",
        });
    }
    if augmented {
        ledger.extend(uspp_entries(true));
        if paw_species {
            let mut entry = paw_entry(true);
            entry.energy_ha = paw.as_ref().map(|p| p.one_center_total_ha);
            ledger.push(entry);
        }
    }
    if state.options.mixed_basis.is_some() {
        ledger.push(DerivativeEntry {
            term_id: "pulay",
            owner: "physics::mixed_basis",
            active: true,
            energy_ha: None,
            included_in: "audit_only",
            dependencies: Vec::new(),
            force_available: true,
            stress_available: true,
            reason: "analytic mixed-basis Pulay force and frozen-Miller strain derivative for atom-centered AO complement",
        });
    }
    if let Some(h) = hubbard_force_delivery(state)? {
        let mut entry = hubbard_entry(true);
        entry.force_available = true;
        entry.energy_ha = Some(h.ledger.energy_ha);
        entry.reason =
            "serial NC pure-PW explicit Hubbard projector force; stress and MPI unqualified";
        ledger.push(entry);
    }
    require_complete(&ledger).map_err(ScfError::Numerical)?;
    Ok(Validated {
        verification: if unverified {
            "unverified"
        } else if verified {
            "verified"
        } else {
            "strict_certificate"
        },
        ledger,
        quantity,
    })
}

/// Polar-vector transformation A R A^-1 and the SCF atom permutation. No
/// optimizer constraint or subtraction of a residual net force is performed.
pub(crate) fn symmetrize(
    cell: &Cell,
    values: &mut Vec<[f64; 3]>,
    ops: &[dft_geometry::symmetry::SymmetryOperation],
) -> Result<(), ScfError> {
    if ops.is_empty() {
        return Ok(());
    }
    let mut result = vec![[0.0; 3]; values.len()];
    for op in ops {
        if op.atom_permutation.len() != values.len() {
            return Err(ScfError::InvalidInput(
                "forces.symmetry: invalid permutation",
            ));
        }
        let mut seen = vec![false; values.len()];
        for (i, v) in values.iter().enumerate() {
            let target = op.atom_permutation[i];
            if target >= values.len() || seen[target] {
                return Err(ScfError::InvalidInput(
                    "forces.symmetry: invalid permutation",
                ));
            }
            seen[target] = true;
            let f = cell.cartesian_bohr_to_fractional(*v);
            let rotated = cell.fractional_to_cartesian_bohr(std::array::from_fn(|a| {
                (0..3).map(|b| op.rotation[a][b] as f64 * f[b]).sum()
            }));
            for (a, component) in rotated.iter().enumerate() {
                result[target][a] += component / ops.len() as f64;
            }
        }
    }
    *values = result;
    Ok(())
}

#[cfg(test)]
#[path = "gd2_timing_tests.rs"]
mod gd2_timing_tests;

#[cfg(test)]
mod tests {
    use super::*;
    /// MPI-DERIV: global k order on every rank count, and a failing block on
    /// one rank is reported on every rank (no rank left in the collective).
    #[test]
    fn distributed_blocks_keep_order_and_report_failures() {
        let matrix = ComplexMatrix::zeros(1, 1).unwrap();
        let occupations = [2.0];
        let blocks: Vec<DerivativeBlock<'_>> = (0..5)
            .map(|i| {
                (
                    KPoint {
                        fractional: [i as f64, 0., 0.],
                        weight: 1.,
                    },
                    &matrix,
                    &occupations[..],
                )
            })
            .collect();
        for ranks in [2, 3, 7] {
            let results = dft_mpi::simulate(ranks, |comm| {
                crate::parallel::set_communicator(Some(std::sync::Arc::new(comm.clone())));
                let mut order = Vec::new();
                let ok = accumulate_blocks(
                    &blocks,
                    2,
                    |b, out| {
                        out.copy_from_slice(&[b.0.fractional[0], -b.0.fractional[0]]);
                        Ok(())
                    },
                    |p| order.push(p.to_vec()),
                );
                let failed = accumulate_blocks(
                    &blocks,
                    2,
                    |b, _| {
                        if b.0.fractional[0] == 3. {
                            Err(ScfError::NonFinite)
                        } else {
                            Ok(())
                        }
                    },
                    |_| {},
                );
                crate::parallel::set_communicator(None);
                (ok.is_ok(), order, failed.is_err())
            });
            for (ok, order, failed) in results {
                assert!(ok && failed);
                let expected: Vec<_> = (0..5).map(|i| vec![i as f64, -(i as f64)]).collect();
                assert_eq!(order, expected);
            }
        }
    }
    #[test]
    fn symmetry_rotates_polar_vectors_and_permutes_atoms() {
        use dft_geometry::symmetry::{SpinAction, SymmetryOperation};
        let cell = Cell::from_user_rows_bohr([[8., 0., 0.], [0., 8., 0.], [0., 0., 8.]]).unwrap();
        let identity = SymmetryOperation {
            rotation: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            translation: [0.; 3],
            atom_permutation: vec![0, 1],
            spin_action: SpinAction::Identity,
            antiunitary: false,
            model_invariance_proof: "test",
        };
        let inversion = SymmetryOperation {
            rotation: [[-1, 0, 0], [0, -1, 0], [0, 0, -1]],
            atom_permutation: vec![1, 0],
            ..identity.clone()
        };
        let mut values = vec![[1., 2., 3.], [2., 4., 6.]];
        symmetrize(&cell, &mut values, &[identity, inversion]).unwrap();
        assert_eq!(values, vec![[-0.5, -1., -1.5], [0.5, 1., 1.5]]);
    }
}
