//! Isolated Track A PW + AO mixed-basis SCF & analytic force driver (ADR 0065).
//!
//! Dispatched strictly on opt-in `ScfOptions::mixed_basis.is_some()` from
//! `refscf::api::run_request` and `forces::forces`. Pure-PW hot paths and
//! `EnergyAudit` remain completely untouched.

use crate::{
    ElectronicState, ForceResult, ForceState, ScfError, ScfOptions, ScfOutcome, ScfResult,
    SpeciesPotential,
    energy::{EnergyAudit, core_ledger, local_energy},
    force_identity::{ModelDescription, OccupationIdentity},
    model::{
        AtomicStartReport, FixedPointCertificate, IterationRecord, KPointSolution, PhaseTimings,
        StartDensity, ThermodynamicLedger, Verification, VerificationAttempt, VerificationReport,
    },
    refscf::{
        api::{Request, Run},
        broyden::{ConditioningDiagnostics, Diagnostics as BroydenDiagnostics},
        driver, electronic, kept_hx, memory,
        record::{SetupTimings, SolveRecord},
    },
    refstart::{DensityStartKind, OrbitalStartKind, StartInput, StartReport},
};
use dft_basis::{FftGridSpec, PlaneWaveBasis};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_mpi::Collective;
use dft_numerics::linalg::ComplexMatrix;
use dft_physics::{
    data::{Array3, Complex64, Fft3d, FftPlan3d, Hartree},
    density,
    ewald::{self, EwaldOptions, Ion},
    forces as force_terms,
    hamiltonian::{Hamiltonian, NonlocalOperator, Species, ionic_local, structure_factor},
    hartree, kinetic,
    mixed_basis::{
        MixedBasisError, MixedBasisHamiltonian, MixedBasisKReport, MixedBasisReport,
        MixedBasisSpace, MixedBasisSpecies, pulay_forces_at_k,
    },
    occupations::{Constraint, Evaluation, FermiDirac, Layout},
};
use dft_solvers::{
    EigenSolution,
    mixing::{DensityMixer, LinearMixer, PulayMixer},
};
use std::f64::consts::PI;
use std::time::{Duration, Instant};

// Experimental spin SCF qualification; production remains fail-closed until its gates pass.
#[cfg(test)]
mod spin;

/// Mixed-basis telemetry and native mixed-basis eigenvectors attached to `ScfResult`
/// and `electronic::Run` when `ScfOptions::mixed_basis` is active.
#[derive(Clone, Debug)]
pub struct MixedBasisResult {
    pub report: MixedBasisReport,
    /// Native orbitals with explicit scalar or up/down channel identity.
    /// Shape validation does not certify orthonormality or a shared spatial basis.
    pub orbitals_mixed: MixedBasisOrbitals,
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
                "mixed_basis scalar forces cannot consume collinear native orbitals",
            ))
    }
}

fn mb_err(e: MixedBasisError) -> ScfError {
    match e {
        MixedBasisError::InvalidConfig(msg) => ScfError::Numerical(msg),
        other => ScfError::Numerical(other.to_string()),
    }
}

/// Fail-closed Phase 1 compatibility validation for `ScfOptions::mixed_basis` (ADR 0065 §4).
pub(crate) fn validate_request(input: &StartInput<'_>, request: &Request) -> Result<(), ScfError> {
    let Some(cfg) = input.options.mixed_basis.as_deref() else {
        return Ok(());
    };
    cfg.validate(input.options.cutoff_hartree).map_err(mb_err)?;

    if input.options.hubbard.is_some() {
        return Err(ScfError::InvalidInput(
            "mixed_basis cannot be combined with hubbard in Phase 1",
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
    if request.symmetry.is_some() || input.options.crystal_density_group {
        return Err(ScfError::InvalidInput(
            "mixed_basis requires symmetry.mode = \"off\" in Phase 1",
        ));
    }
    if request.derivatives.stress {
        return Err(ScfError::InvalidInput(
            "mixed_basis does not support analytic stress in Phase 1; disable output.stress",
        ));
    }
    if request.seed.is_some() || request.save_ionic_seed {
        return Err(ScfError::InvalidInput(
            "mixed_basis does not support ionic seeds in Phase 1",
        ));
    }
    if input.options.strain_reference.is_some() {
        return Err(ScfError::InvalidInput(
            "mixed_basis does not support frozen-Miller strain_reference in Phase 1",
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
            electronic::Policy::FixedSpin(_) | electronic::Policy::SpinFermiDirac { .. } => {
                return Err(ScfError::InvalidInput(
                    "mixed_basis does not support spin-polarized calculations in Phase 1",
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

struct KSolvePack {
    evals: Vec<f64>,
    residuals: Vec<f64>,
    u_mixed: ComplexMatrix,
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
fn solve_all_k_points<K: Collective>(
    comm: &K,
    mb_hams: &[MixedBasisHamiltonian],
    nbands: usize,
    eig_tol: f64,
    max_iter: usize,
    warm: &[Option<ComplexMatrix>],
) -> Result<Vec<KSolvePack>, ScfError> {
    let nk = mb_hams.len();
    if comm.size() <= 1 || nk <= 1 {
        let mut out = Vec::with_capacity(nk);
        for (ik, mb) in mb_hams.iter().enumerate() {
            let solved = mb
                .solve_eigenpairs(nbands, eig_tol, max_iter, warm[ik].as_ref())
                .map_err(mb_err)?;
            out.push(KSolvePack {
                evals: solved.eigenvalues,
                residuals: solved.residuals,
                u_mixed: solved.eigenvectors,
                iters: solved.iterations,
                h_columns: solved.h_columns,
                restarts: solved.restarts,
            });
        }
        return Ok(out);
    }

    // Distribute k-points across MPI ranks and allgatherv in global k-point order
    // so multi-rank results are bit-identical to np=1.
    let counts_k = dft_mpi::block_counts(nk, comm.size());
    let disps_k = dft_mpi::block_displacements(&counts_k);
    let rank = comm.rank();
    let my_start = disps_k[rank];
    let my_end = my_start + counts_k[rank];

    let k_payload_len = |ik: usize| -> usize {
        let n_m = mb_hams[ik].space().n_mixed();
        3 + nbands + nbands + 2 * n_m * nbands
    };
    let rank_len = |r: usize| -> usize {
        let s = disps_k[r];
        let e = s + counts_k[r];
        1 + (s..e).map(k_payload_len).sum::<usize>()
    };
    let recv_counts: Vec<usize> = (0..comm.size()).map(rank_len).collect();
    let mut local_buf = vec![0.0_f64; recv_counts[rank]];
    let mut failure: Option<ScfError> = None;
    let mut cursor = 1usize;

    for ik in my_start..my_end {
        match mb_hams[ik].solve_eigenpairs(nbands, eig_tol, max_iter, warm[ik].as_ref()) {
            Ok(solved) => {
                local_buf[cursor] = solved.iterations as f64;
                local_buf[cursor + 1] = solved.h_columns as f64;
                local_buf[cursor + 2] = solved.restarts as f64;
                cursor += 3;
                local_buf[cursor..cursor + nbands].copy_from_slice(&solved.eigenvalues);
                cursor += nbands;
                local_buf[cursor..cursor + nbands].copy_from_slice(&solved.residuals);
                cursor += nbands;
                for z in solved.eigenvectors.as_slice() {
                    local_buf[cursor] = z.re;
                    local_buf[cursor + 1] = z.im;
                    cursor += 2;
                }
            }
            Err(e) => {
                local_buf[0] = 1.0;
                failure = Some(mb_err(e));
                break;
            }
        }
    }

    let mut all_buf = vec![0.0_f64; recv_counts.iter().sum()];
    comm.allgatherv_f64(&local_buf, &recv_counts, &mut all_buf)
        .map_err(|e| ScfError::Numerical(format!("mixed_basis k-point gather failed: {e}")))?;

    if let Some(e) = failure {
        return Err(e);
    }
    let mut offset = 0usize;
    let mut out = Vec::with_capacity(nk);
    for (r, &rcount) in recv_counts.iter().enumerate() {
        if all_buf[offset] != 0.0 {
            return Err(ScfError::Numerical(
                "mixed_basis k-point eigensolve failed on another MPI rank".into(),
            ));
        }
        let mut pos = offset + 1;
        let s = disps_k[r];
        let e = s + counts_k[r];
        for mb_ham in mb_hams.iter().take(e).skip(s) {
            let n_m = mb_ham.space().n_mixed();
            let iters = all_buf[pos] as usize;
            let h_columns = all_buf[pos + 1] as usize;
            let restarts = all_buf[pos + 2] as usize;
            pos += 3;
            let evals = all_buf[pos..pos + nbands].to_vec();
            pos += nbands;
            let residuals = all_buf[pos..pos + nbands].to_vec();
            pos += nbands;
            let mut data = Vec::with_capacity(n_m * nbands);
            for _ in 0..(n_m * nbands) {
                data.push(Complex64::new(all_buf[pos], all_buf[pos + 1]));
                pos += 2;
            }
            let u_mixed = ComplexMatrix::new(n_m, nbands, data)
                .map_err(|err| ScfError::Numerical(err.to_string()))?;
            out.push(KSolvePack {
                evals,
                residuals,
                u_mixed,
                iters,
                h_columns,
                restarts,
            });
        }
        offset += rcount;
    }
    Ok(out)
}

struct MapEval {
    packs: Vec<KSolvePack>,
    psi_aug: Vec<ComplexMatrix>,
    occupations_per_k: Vec<Vec<f64>>,
    fd_eval: Option<Evaluation>,
    n_out: Array3<f64>,
    audit: EnergyAudit,
    max_eig_res: f64,
    timings: PhaseTimings,
}

#[allow(clippy::too_many_arguments)]
fn evaluate_ks_map<K: Collective>(
    comm: &K,
    cell: &Cell,
    options: &ScfOptions,
    points: &[KPoint],
    bases_aug: &[PlaneWaveBasis],
    grids_aug: &[FftGridSpec],
    mb_hams: &mut [MixedBasisHamiltonian],
    ionic_real: &Array3<f64>,
    ionic_g: &Array3<Complex64>,
    core_density: Option<&Array3<f64>>,
    ewald_total: f64,
    n_in: &Array3<f64>,
    nbands: usize,
    electrons: f64,
    fixed_occ: Option<&[f64]>,
    fd_theta: Option<f64>,
    eig_tol: f64,
    warm: &[Option<ComplexMatrix>],
    fft: &mut FftPlan3d,
    xc_scratch: &mut Array3<f64>,
) -> Result<MapEval, ScfError> {
    let dims = grids_aug[0].dims();
    let volume = cell.volume_bohr3();
    let dv = volume / (dims[0] * dims[1] * dims[2]) as f64;
    let mut timings = PhaseTimings::default();

    let t0 = Instant::now();
    let h_in = hartree::evaluate_compensated(n_in, cell, fft)?;
    let xc_in = options.evaluate_xc(n_in, core_density, xc_scratch, cell, fft, None)?;
    let mut v_eff = Array3::zeros(dims);
    for (((dst, &v_ion), &v_h), &v_xc) in v_eff
        .iter_mut()
        .zip(ionic_real)
        .zip(&h_in.potential)
        .zip(&xc_in.potential)
    {
        *dst = v_ion + v_h.re + v_xc;
    }
    for mb in mb_hams.iter_mut() {
        mb.set_local_potential(v_eff.clone()).map_err(mb_err)?;
    }
    timings.potential = t0.elapsed();

    let t1 = Instant::now();
    let packs = solve_all_k_points(
        comm,
        mb_hams,
        nbands,
        eig_tol,
        options.davidson_max_iterations.max(100),
        warm,
    )?;
    timings.diagonalization = t1.elapsed();

    let nk = points.len();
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

    let t2 = Instant::now();
    let mut n_out = Array3::zeros(dims);
    let mut psi_aug_list = Vec::with_capacity(nk);
    let mut psi_cols_list: Vec<Vec<Vec<Complex64>>> = Vec::with_capacity(nk);
    for ik in 0..nk {
        let psi_aug = mb_hams[ik].lift_block(&packs[ik].u_mixed).map_err(mb_err)?;
        let cols: Vec<Vec<Complex64>> = (0..nbands).map(|b| psi_aug.column(b).to_vec()).collect();
        let w_occ: Vec<f64> = occupations_per_k[ik]
            .iter()
            .map(|&f| f * points[ik].weight)
            .collect();
        let n_k = density::from_orbitals(&cols, &w_occ, &grids_aug[ik], volume, fft)?;
        n_out += &n_k;
        psi_aug_list.push(psi_aug);
        psi_cols_list.push(cols);
    }
    timings.density = t2.elapsed();

    let t3 = Instant::now();
    let h_out = hartree::evaluate_compensated(&n_out, cell, fft)?;
    let xc_out = options.evaluate_xc(&n_out, core_density, xc_scratch, cell, fft, None)?;
    let local = local_energy(&n_out, ionic_g, volume, fft)?;
    let charge = n_out.sum() * dv;

    let mut kinetic_sum = 0.0_f64;
    let mut nonlocal_sum = 0.0_f64;
    let mut band_sum = 0.0_f64;
    let mut eig_bound = 0.0_f64;
    let mut max_eig_res = 0.0_f64;

    for ik in 0..nk {
        let w_k = points[ik].weight;
        let occ = &occupations_per_k[ik];
        kinetic_sum += w_k * kinetic::energy(&bases_aug[ik], &psi_cols_list[ik], occ)?.0;

        let nl = mb_hams[ik].ham_aug().nonlocal();
        let band_slices: Vec<&[Complex64]> = psi_cols_list[ik].iter().map(Vec::as_slice).collect();
        let mut nl_vals = vec![0.0_f64; nbands];
        nl.expectation_values(&band_slices, &mut nl_vals)?;
        for b in 0..nbands {
            nonlocal_sum += w_k * occ[b] * nl_vals[b];
            band_sum += w_k * occ[b] * packs[ik].evals[b];
            eig_bound += w_k * occ[b] * packs[ik].residuals[b];
            if occ[b] > 0.0 || fd_theta.is_some() {
                max_eig_res = max_eig_res.max(packs[ik].residuals[b]);
            }
        }
    }

    let double_counting = dv
        * n_out
            .iter()
            .zip(&h_in.potential)
            .zip(&xc_in.potential)
            .map(|((&n, h), &x)| n * (h.re + x))
            .sum::<f64>();
    let harris_foulkes =
        band_sum - h_in.energy.0 + xc_in.energy.0 - xc_in.potential_integral.0 + ewald_total;
    let band_form = band_sum - double_counting + h_out.energy.0 + xc_out.energy.0 + ewald_total;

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

    let audit = EnergyAudit {
        xc_floor: None,
        hubbard: None,
        paw: None,
        nlcc: core_ledger(core_density, &n_out, &xc_out, volume),
        solvation: None,
        embedding: None,
        kinetic: kinetic_sum,
        local,
        local_zero_mode: charge * ionic_g[[0, 0, 0]].re,
        nonlocal: nonlocal_sum,
        hartree: h_out.energy.0,
        xc: xc_out.energy.0,
        ewald: ewald_total,
        band_sum,
        double_counting,
        band_form,
        harris_foulkes,
        functional_difference_bound: rh.abs() + rx.abs() + eig_bound,
    };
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
        psi_aug: psi_aug_list,
        occupations_per_k,
        fd_eval,
        n_out,
        audit,
        max_eig_res,
        timings,
    })
}

/// Top-level mixed-basis SCF entry point dispatched from `refscf::api::run_request`.
pub(crate) async fn run_request<K: Collective>(
    input: StartInput<'_>,
    request: &mut Request,
    comm: &K,
) -> Result<Run, ScfError> {
    let total_start = Instant::now();
    validate_request(&input, request)?;

    let options = input.options;
    let mb_cfg = options
        .mixed_basis
        .as_deref()
        .ok_or(ScfError::InvalidInput("mixed_basis configuration missing"))?;
    let cell = input.cell;
    let atoms = input.atoms;
    let potentials = input.potentials;

    // Validate k-points.
    let points: Vec<KPoint> = request.points.clone();
    dft_geometry::kpoints::validate(&points).map_err(|e| ScfError::Numerical(e.to_string()))?;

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
    let species = per_atom_species(atoms, &positions, potentials)?;

    // Determine occupation policy & band count.
    let policy = request.policy.take();
    let (fd_theta, nbands, fixed_occ) = match &policy {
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
            (None, nb, Some(occ))
        }
        Some(electronic::Policy::FermiDirac { theta_ha, band_cap }) => {
            let nb = options.bands.unwrap_or(*band_cap).min(*band_cap);
            if 2.0 * (nb as f64) <= electrons {
                return Err(ScfError::InvalidInput(
                    "mixed_basis Fermi-Dirac: 2 * bands must strictly exceed electron count",
                ));
            }
            (Some(*theta_ha), nb, None)
        }
        Some(_) => unreachable!("validated above"),
    };

    // Build augmentation density sphere, FFT grid, ionic local potential, NLCC core, and Ewald.
    let density_basis_aug = PlaneWaveBasis::new(cell, Hartree(4.0 * mb_cfg.ecut_aug_ha))?;
    let density_grid_aug = FftGridSpec::new(
        &density_basis_aug,
        &density_basis_aug,
        options.grid_override,
    )?;
    let dims = density_grid_aug.dims();
    let n_grid = dims[0] * dims[1] * dims[2];
    let volume = cell.volume_bohr3();
    let dv = volume / n_grid as f64;

    let mut fft = FftPlan3d::new(dims)?;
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
    let ewald_energy = ewald::energy(cell, &ions, EwaldOptions::default())?;

    // Build per-k mixed-basis spaces and augmentation Hamiltonians.
    let mut bases_aug = Vec::with_capacity(points.len());
    let mut grids_aug = Vec::with_capacity(points.len());
    let mut mb_hams = Vec::with_capacity(points.len());
    let mut k_reports: Vec<MixedBasisKReport> = Vec::with_capacity(points.len());

    for point in &points {
        let basis_pw =
            PlaneWaveBasis::at_k(cell, Hartree(options.cutoff_hartree), point.fractional)?;
        let basis_aug = PlaneWaveBasis::at_k(cell, Hartree(mb_cfg.ecut_aug_ha), point.fractional)?;
        let grid_aug = FftGridSpec::new(&basis_aug, &density_basis_aug, Some(dims))?;
        let space = MixedBasisSpace::new(cell, &basis_pw, &basis_aug, atoms, &mb_species, mb_cfg)
            .map_err(mb_err)?;
        if nbands > space.n_mixed() {
            return Err(ScfError::InvalidInput(
                "mixed_basis: requested bands exceed mixed-basis dimension",
            ));
        }
        k_reports.push(space.report());
        let nl_aug = NonlocalOperator::new(&basis_aug, volume, &species)?;
        let ham_aug =
            Hamiltonian::new_with_grid(&basis_aug, grid_aug.clone(), Array3::zeros(dims), nl_aug)?;
        let mb_ham = MixedBasisHamiltonian::new(ham_aug, space, mb_cfg.dense_solver_max_dim)
            .map_err(mb_err)?;
        bases_aug.push(basis_aug);
        grids_aug.push(grid_aug);
        mb_hams.push(mb_ham);
    }

    let mb_report = MixedBasisReport::from_k_reports(
        &k_reports,
        options.cutoff_hartree,
        mb_cfg.ecut_aug_ha,
        mb_cfg.enrichment.label(),
    );

    let (mut n_in, density_start_kind) = build_initial_density(
        options,
        &density_basis_aug,
        &density_grid_aug,
        volume,
        &species,
        electrons,
        &mut fft,
    )?;
    let setup_time = total_start.elapsed();

    // Build density mixer.
    let (mut pulay_mixer, mut linear_mixer) = match options.mixing {
        crate::model::Mixing::Linear { beta } => (None, Some(LinearMixer { beta })),
        crate::model::Mixing::Pulay { beta, history }
        | crate::model::Mixing::KerkerPulay { beta, history, .. } => {
            let b = beta.min(request.profile.beta.max(0.2));
            let h = history.max(request.profile.history);
            (
                Some(PulayMixer::new(b, h).map_err(|e| ScfError::Numerical(e.to_string()))?),
                None,
            )
        }
    };
    let linear_beta = match options.mixing {
        crate::model::Mixing::Linear { beta }
        | crate::model::Mixing::Pulay { beta, .. }
        | crate::model::Mixing::KerkerPulay { beta, .. } => beta.min(0.4),
    };

    // Convergence tolerances.
    let std_thresh = options.standard.map(|p| p.threshold_ha);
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
    let mut prev_energy: Option<f64> = None;
    let mut prev_density_l2 = 1.0_f64;
    let mut mixing_resets = 0usize;
    let mut converged = false;
    let mut final_eval: Option<MapEval> = None;

    let mean_density = electrons / volume;

    for iter in 1..=options.max_iterations.max(1) {
        let eig_tol = if iter == 1 {
            options.initial_eigen_tolerance.min(1e-5)
        } else {
            (prev_density_l2 * 1e-2).clamp((0.05 * final_eig_tol).min(1e-11), 1e-5)
        };

        let mut eval = evaluate_ks_map(
            comm,
            cell,
            options,
            &points,
            &bases_aug,
            &grids_aug,
            &mut mb_hams,
            &ionic_real,
            &ionic_g,
            core_density.as_ref(),
            ewald_energy.energy.0,
            &n_in,
            nbands,
            electrons,
            fixed_occ.as_deref(),
            fd_theta,
            eig_tol,
            &warm,
            &mut fft,
            &mut xc_scratch,
        )?;

        for (slot, pack) in warm.iter_mut().zip(&eval.packs) {
            *slot = Some(pack.u_mixed.clone());
        }

        let density_l2 = (dv
            * eval
                .n_out
                .iter()
                .zip(&n_in)
                .map(|(&o, &i)| (o - i) * (o - i))
                .sum::<f64>())
        .sqrt();
        let coulomb_err = hartree_difference_energy(
            &eval.n_out,
            &n_in,
            &density_basis_aug,
            &density_grid_aug,
            volume,
            &mut fft,
        )?;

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

        let criteria_met = (iter >= 2 || density_l2 <= 1e-12)
            && density_l2 <= density_tol
            && coulomb_err <= coulomb_tol
            && energy_change.is_none_or(|de| de <= energy_tol)
            && d_band <= audit_tol
            && d_hf <= audit_tol
            && eval.audit.functional_difference_bound <= audit_tol.max(1e-9)
            && eval.max_eig_res <= final_eig_tol;

        let mut mix_time = Duration::ZERO;
        let mut mixer_reset = false;
        let mut mixing_fraction = 1.0_f64;

        if !criteria_met && iter < options.max_iterations {
            let t_mix = Instant::now();
            let in_slice = n_in
                .as_slice()
                .ok_or(ScfError::InvalidInput("mixed_basis: noncontiguous density"))?;
            let out_slice = eval
                .n_out
                .as_slice()
                .ok_or(ScfError::InvalidInput("mixed_basis: noncontiguous density"))?;

            let proposed = if let Some(pm) = &mut pulay_mixer {
                pm.mix(in_slice, out_slice, mean_density)
            } else {
                linear_mixer
                    .as_mut()
                    .expect("linear mixer")
                    .mix(in_slice, out_slice, mean_density)
            };

            let mut next_vec = match proposed {
                Ok(v) => v,
                Err(_) => {
                    if let Some(pm) = &mut pulay_mixer {
                        pm.reset();
                        mixer_reset = true;
                        mixing_resets += 1;
                    }
                    in_slice
                        .iter()
                        .zip(out_slice)
                        .map(|(&a, &b)| a + linear_beta * (b - a))
                        .collect()
                }
            };

            // Positivity feasibility check so LDA/PBE never see large negative density.
            let min_prop = next_vec.iter().copied().fold(f64::INFINITY, f64::min);
            if min_prop < -1e-14 {
                if let Some(pm) = &mut pulay_mixer {
                    pm.reset();
                    mixer_reset = true;
                    mixing_resets += 1;
                }
                mixing_fraction = linear_beta;
                next_vec = in_slice
                    .iter()
                    .zip(out_slice)
                    .map(|(&a, &b)| a + linear_beta * (b - a))
                    .collect();
            }
            n_in = Array3::from_shape_vec(dims, next_vec)
                .map_err(|e| ScfError::Numerical(e.to_string()))?;
            mix_time = t_mix.elapsed();
        }

        eval.timings.mixing = mix_time;
        if policy.is_some() {
            let entropy_ha = eval.fd_eval.map_or(0.0, |fd| fd.entropy_term_ha);
            let el_count = eval.fd_eval.map_or(charge_out, |fd| fd.electron_count);
            let total_ha = eval.audit.total_hartree();
            let pulay_step = pulay_mixer.as_ref().and_then(|pm| pm.last_step());
            let mixing_diag = BroydenDiagnostics {
                iteration: iter,
                occupancy: pulay_mixer.as_ref().map_or(0, |pm| pm.history_len()),
                inserted_slot: None,
                gamma_l2: pulay_step.map_or(0.0, |p| p.step_norm),
                gamma_max: pulay_step.map_or(0.0, |p| p.residual_norm),
                condition: pulay_step
                    .map(|p| p.gram_condition)
                    .filter(|c| c.is_finite()),
            };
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
                dr2_ry: 2.0 * coulomb_err,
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
                history_conditioning: ConditioningDiagnostics::default(),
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
            mixing_history_used: pulay_mixer.as_ref().map(|pm| pm.history_len()),
            mixing_resets,
            mixing_raw_recovery: false,
            fixed_point_certificate: None,
            timings: eval.timings.clone(),
            pulay: pulay_mixer.as_ref().and_then(|pm| pm.last_step().cloned()),
        });

        prev_energy = Some(var_energy);
        prev_density_l2 = density_l2;

        if criteria_met {
            converged = true;
            final_eval = Some(eval);
            break;
        }
        if iter == options.max_iterations {
            final_eval = Some(eval);
        }
    }

    let mut delivered = final_eval.expect("at least one SCF iteration ran");

    // Fixed-point verification / strict certificate evaluation on delivered output density.
    let mut verification: Option<VerificationReport> = None;
    let mut verification_calls: Vec<(usize, usize, SolveRecord)> = Vec::new();
    if converged {
        let verify_tol = (0.05 * final_eig_tol).min(1e-12);
        let t_ver = Instant::now();
        let ver_eval = evaluate_ks_map(
            comm,
            cell,
            options,
            &points,
            &bases_aug,
            &grids_aug,
            &mut mb_hams,
            &ionic_real,
            &ionic_g,
            core_density.as_ref(),
            ewald_energy.energy.0,
            &delivered.n_out,
            nbands,
            electrons,
            fixed_occ.as_deref(),
            fd_theta,
            verify_tol,
            &warm,
            &mut fft,
            &mut xc_scratch,
        )?;
        let ver_wall = t_ver.elapsed();
        let ver_coulomb = hartree_difference_energy(
            &ver_eval.n_out,
            &delivered.n_out,
            &density_basis_aug,
            &density_grid_aug,
            volume,
            &mut fft,
        )?;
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
                if delivered.occupations_per_k[ik][b] > 0.0 {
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

        // Adopt the polished high-precision eigenpairs and density from the verification map
        // so that residual norms ||(H - eps) psi|| <= 1e-11 for exact analytic Pulay forces.
        delivered = ver_eval;

        if let Some(std_prof) = options.standard
            && options.verification == Verification::FixedPoint
        {
            let threshold_ha = std_prof.threshold_ha;
            let passed = ver_coulomb.is_finite() && ver_coulomb < threshold_ha;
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

    let orbitals_mixed: Vec<ComplexMatrix> =
        delivered.packs.iter().map(|p| p.u_mixed.clone()).collect();
    let mb_result = MixedBasisResult {
        report: mb_report,
        orbitals_mixed: MixedBasisOrbitals::from_unpolarized(orbitals_mixed)?,
    };

    let identity = ModelDescription::new(cell, atoms, potentials, options, dims, points.clone());
    let start_report = StartReport {
        density: density_start_kind,
        orbitals: OrbitalStartKind::Kinetic,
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
                orbitals: delivered.psi_aug[ik].clone(),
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

        let el_run = electronic::Run {
            map_diagnostics: Vec::new(),
            stalls: Vec::new(),
            start_report,
            symmetry: None,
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
            hubbard: None,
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
                eigenvectors: delivered.psi_aug[ik].clone(),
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
        crystal_density_group: false,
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
        symmetry: None,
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
    let start = Instant::now();
    let validated = crate::forces::validate(state)?;
    let mut timings = vec![("validate", start.elapsed().as_secs_f64())];
    let mut clock = Instant::now();
    let mut lap = |name: &'static str, timings: &mut Vec<(&'static str, f64)>| {
        timings.push((name, clock.elapsed().as_secs_f64()));
        clock = Instant::now();
    };

    if !state.symmetry.is_empty() {
        return Err(ScfError::InvalidInput(
            "mixed_basis forces require symmetry.mode = \"off\" in Phase 1",
        ));
    }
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
    let (density, k_evals, blocks, stored_mixed): ForceStateParts<'_> = match &state.electronic {
        ElectronicState::Fixed(r) => (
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
        ),
        ElectronicState::Reference(r) => {
            if r.density.len() != 1 || r.blocks.len() != 1 {
                return Err(ScfError::InvalidInput(
                    "mixed_basis forces require unpolarized electronic state",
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

    if stored_mixed.is_some_and(|blocks| blocks.len() != k_evals.len()) {
        return Err(ScfError::InvalidInput(
            "mixed_basis forces: native orbital k-point count does not match delivered state",
        ));
    }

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
        ..
    } = build_species_and_positions(cell, state.atoms, state.potentials)?;
    let species = per_atom_species(state.atoms, &positions, state.potentials)?;

    let density_basis_aug = PlaneWaveBasis::new(cell, Hartree(4.0 * mb_cfg.ecut_aug_ha))?;
    let dg = FftGridSpec::new(&density_basis_aug, &density_basis_aug, Some(dims))?;

    let mut fft = FftPlan3d::new(dims)?;
    let mut reciprocal = Array3::zeros(dims);
    fft.to_reciprocal(&density.mapv(|x| Complex64::new(x, 0.0)), &mut reciprocal)?;
    let density_g = dg.gather(&reciprocal)?;
    lap("setup", &mut timings);

    // 1. Local ionic force on augmentation density sphere.
    let local =
        force_terms::local_or_core(&density_basis_aug, volume, &species, &density_g, false)?;
    lap("local", &mut timings);

    // 2. Effective local potential (needed for both NLCC core forces and Pulay residual).
    let ionic_g_vec = ionic_local(&density_basis_aug, volume, &species)?;
    let mut ionic_real_c = Array3::zeros(dims);
    fft.to_real(&dg.scatter(&ionic_g_vec)?, &mut ionic_real_c)?;
    let ionic_real = ionic_real_c.mapv(|z| z.re);

    let core_density = density::core_density(&density_basis_aug, &dg, volume, &species, &mut fft)?;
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
        force_terms::local_or_core(
            &density_basis_aug,
            volume,
            &species,
            &dg.gather(&reciprocal)?,
            true,
        )?
    } else {
        vec![[0.0; 3]; state.atoms.len()]
    };
    lap("core", &mut timings);

    let mut v_eff = Array3::zeros(dims);
    for (((dst, &v_ion), &v_h), &v_xc) in v_eff
        .iter_mut()
        .zip(&ionic_real)
        .zip(&h_grid.potential)
        .zip(&xc_grid.potential)
    {
        *dst = v_ion + v_h.re + v_xc;
    }

    // 3. Ewald ionic force.
    let ewald = ewald::forces(cell, &ions, EwaldOptions::default())?;
    lap("ewald", &mut timings);

    // 4. Augmentation-basis nonlocal force + exact analytic Pulay force per k-point.
    let natoms = state.atoms.len();
    let mut nonlocal = vec![[0.0; 3]; natoms];
    let mut pulay = vec![[0.0; 3]; natoms];
    let mut band_passes = 0usize;

    for (ik, &(point, psi_aug, occupations)) in blocks.iter().enumerate() {
        let basis_pw = PlaneWaveBasis::at_k(
            cell,
            Hartree(state.options.cutoff_hartree),
            point.fractional,
        )?;
        let basis_aug = PlaneWaveBasis::at_k(cell, Hartree(mb_cfg.ecut_aug_ha), point.fractional)?;
        let grid_aug = FftGridSpec::new(&basis_aug, &density_basis_aug, Some(dims))?;
        let space = MixedBasisSpace::new(
            cell,
            &basis_pw,
            &basis_aug,
            state.atoms,
            &mb_species,
            mb_cfg,
        )
        .map_err(mb_err)?;

        let nl_aug = NonlocalOperator::new(&basis_aug, volume, &species)?;
        let w_occ: Vec<f64> = occupations.iter().map(|&f| f * point.weight).collect();
        let nl_k = force_terms::nonlocal(&nl_aug, &basis_aug, psi_aug, &w_occ)?;
        for (acc, f) in nonlocal.iter_mut().zip(nl_k) {
            for a in 0..3 {
                acc[a] += f[a];
            }
        }

        let ham_aug = Hamiltonian::new_with_grid(&basis_aug, grid_aug, v_eff.clone(), nl_aug)?;
        let u_mixed_owned;
        let u_mixed = if let Some(stored) = stored_mixed.and_then(|s| s.get(ik)) {
            stored
        } else {
            u_mixed_owned = space.project_block(psi_aug).map_err(mb_err)?;
            &u_mixed_owned
        };
        let pulay_k = pulay_forces_at_k(
            &space,
            &ham_aug,
            u_mixed,
            k_evals[ik],
            occupations,
            point.weight,
            mb_cfg.truncation_force_policy,
        )
        .map_err(mb_err)?;
        for (acc, f) in pulay.iter_mut().zip(pulay_k) {
            for a in 0..3 {
                acc[a] += f[a];
            }
        }
        band_passes += occupations.len();
    }
    lap("nonlocal_and_pulay", &mut timings);

    crate::forces::assemble_with_pulay(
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
    )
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
