//! Fixed-density bands of an ultrasoft / PAW run (ticket USPP-PAW-NSCF-BANDS,
//! ADR 0067 decision 10, stage S5).
//!
//! The augmented state of the converged SCF is frozen and rebuilt at the new
//! k points:
//! 1. the supplied density is the TOTAL density `n = ~n + n_aug` on the SCF
//!    dense grid; `V_eff = V_loc + V_H[n] + V_xc[n (+ n_core)]` is formed by
//!    the same field kernel as the SCF map (`map::cached_fields`);
//! 2. `D^eff = D^0 + int V_eff Q` from that dense potential
//!    (`uspp::update_couplings`); a PAW run adds `D^PAW[rho_ij]` evaluated at
//!    the SCF's delivered one-centre occupancies, held frozen (never
//!    recomputed from the NSCF bands);
//! 3. the projectors, `S` and the generalized operators are built at the new
//!    k points by the ordinary k start (with the SCF's dense and smooth grids
//!    pinned, so a dual grid restricts `V_eff` exactly as the SCF did);
//! 4. `H x = eps S x` is solved by the generalized reference Davidson; every
//!    band carries a fresh `||H x - eps S x||` and the block a fresh
//!    `max |X^H S X - I|` from an independent `H`/`S` application.
//!
//! Collinear spin, the dense / Chebyshev solvers and band persistence
//! (`BandStore`) are rejected by name on this path.
use super::nscf::{
    AugmentedNscfReport, AugmentedScfState, BandOptions, BandSolver, BandStats, Bands, NscfResult,
};
use crate::{
    model::ScfError,
    refstart::{self, StartInput},
};
use dft_geometry::kpoints::KPoint;
use dft_mpi::Collective;
use dft_numerics::linalg::ComplexMatrix;
use dft_physics::{
    data::Array3,
    uspp::{DistributedGeneralizedComplexHamiltonian, accumulate_becsum, unpack_blocks},
};
use dft_solvers::ref_davidson;

/// Gross-failure bound of the fresh S-orthonormality defect of the returned
/// bands (the certification value is reported; the tests gate `<= 1e-12`).
const S_DEFECT_FAIL: f64 = 1e-10;

/// Fresh certificate of one k block.
struct Certificate {
    residuals: Vec<f64>,
    s_defect: f64,
    soft_norm: Vec<f64>,
    augmentation: Vec<f64>,
    projections: ComplexMatrix,
}

/// Independent `H x`, `S x` and `P^H x` of the returned vectors: residuals
/// `||H x - eps S x||`, `max |X^H S X - I|`, the per-band soft norm `x^H x`
/// and augmentation charge `sum_I sum_ab Re(conj(b_a) b_b) q_ab`.
fn certify<K: Collective>(
    comm: &K,
    op: &mut DistributedGeneralizedComplexHamiltonian,
    x: &ComplexMatrix,
    eigenvalues: &[f64],
    channels: &[usize],
    q: &[Vec<f64>],
) -> Result<Certificate, ScfError> {
    let (rows, bands) = (x.rows(), x.cols());
    op.ensure_capacity(bands)
        .map_err(|e| ScfError::Numerical(format!("USPP NSCF: {e}")))?;
    let mut hx = ComplexMatrix::zeros(rows, bands).map_err(super::numerical)?;
    let mut sx = ComplexMatrix::zeros(rows, bands).map_err(super::numerical)?;
    op.apply_h_and_s_block(comm, x, &mut hx, &mut sx)
        .map_err(super::numerical)?;
    // [r2 (bands) | soft (bands) | Re G (bands^2) | Im G (bands^2)]
    let mut local = vec![0.; 2 * bands + 2 * bands * bands];
    for j in 0..bands {
        let (xc, hc, sc) = (x.column(j), hx.column(j), sx.column(j));
        local[j] = hc
            .iter()
            .zip(sc)
            .map(|(h, s)| (h - eigenvalues[j] * s).norm_sqr())
            .sum();
        local[bands + j] = xc.iter().map(|v| v.norm_sqr()).sum();
    }
    let gram = 2 * bands;
    for a in 0..bands {
        let xa = x.column(a);
        for b in 0..bands {
            let z: dft_physics::data::Complex64 =
                xa.iter().zip(sx.column(b)).map(|(u, v)| u.conj() * v).sum();
            local[gram + a * bands + b] = z.re;
            local[gram + bands * bands + a * bands + b] = z.im;
        }
    }
    let mut total = vec![0.; local.len()];
    comm.tree_sum_f64(&local, &mut total)
        .map_err(super::numerical)?;
    let mut s_defect = 0_f64;
    for a in 0..bands {
        for b in 0..bands {
            let re = total[gram + a * bands + b] - if a == b { 1. } else { 0. };
            let im = total[gram + bands * bands + a * bands + b];
            s_defect = s_defect.max(re.abs()).max(im.abs());
            if re.is_nan() || im.is_nan() {
                s_defect = f64::NAN;
            }
        }
    }
    let projections = op.projections(comm, x).map_err(super::numerical)?;
    let augmentation = (0..bands)
        .map(|n| {
            let column = projections.column(n);
            let mut row = 0;
            let mut charge = 0.;
            for (&m, qa) in channels.iter().zip(q) {
                for a in 0..m {
                    for b in 0..m {
                        let (za, zb) = (column[row + a], column[row + b]);
                        charge += (za.re * zb.re + za.im * zb.im) * qa[a * m + b];
                    }
                }
                row += m;
            }
            charge
        })
        .collect();
    Ok(Certificate {
        residuals: total[..bands].iter().map(|v| v.sqrt()).collect(),
        s_defect,
        soft_norm: total[bands..2 * bands].to_vec(),
        augmentation,
        projections,
    })
}

/// See the module documentation. `frozen` is the SCF record (required for
/// PAW; without it an ultrasoft run uses the grids this start computes).
pub(super) fn solve_bands<K: Collective>(
    input: StartInput<'_>,
    density: &[Array3<f64>],
    frozen: Option<&AugmentedScfState>,
    points: &[KPoint],
    band_options: BandOptions,
    comm: &K,
) -> Result<NscfResult, ScfError> {
    let BandOptions {
        bands,
        tolerance,
        solver,
        ..
    } = band_options;
    if solver != BandSolver::Davidson {
        return Err(ScfError::InvalidInput(
            "USPP/PAW NSCF: only band_solver = \"davidson\" (generalized H x = eps S x) is implemented; the dense and chebyshev band solvers are norm-conserving only",
        ));
    }
    if density.len() != 1 {
        return Err(ScfError::InvalidInput(
            "USPP/PAW NSCF: collinear-spin fixed-density bands/DOS/NSCF are not supported (stage S5); unpolarized only",
        ));
    }
    let paw = super::uspp::paw_active(input.potentials);
    let paw_rho = match (paw, frozen.and_then(|f| f.paw_rho.as_ref())) {
        (true, None) => {
            return Err(ScfError::InvalidInput(
                "PAW NSCF: the converged one-centre occupancies rho_ij of the SCF are required (D^PAW is frozen at them, never recomputed from the NSCF bands)",
            ));
        }
        (true, Some(r)) => Some(r),
        (false, _) => None,
    };
    dft_geometry::kpoints::validate(points).map_err(|e| ScfError::Numerical(e.to_string()))?;
    let n = &density[0];
    let dims = [n.shape()[0], n.shape()[1], n.shape()[2]];
    if dims.contains(&0) || n.iter().any(|v| !v.is_finite() || *v < -1e-14) {
        return Err(ScfError::InvalidInput("reference NSCF: invalid density"));
    }
    if frozen.is_some_and(|f| f.dense_grid != dims) {
        return Err(ScfError::InvalidInput(
            "USPP/PAW NSCF: the supplied density grid differs from the SCF dense grid",
        ));
    }
    // Buffer bands: Davidson solves `width` >= `bands` bands and only the
    // requested ones are certified and returned, so a requested count that
    // cuts a degenerate cluster cannot stall the last band. General rule
    // (not tuned to a system): max(4, bands / 10) extra, capped by the
    // smallest k basis.
    let smallest_basis = points
        .iter()
        .map(|p| {
            dft_basis::KBasisSummary::at_k(
                input.cell,
                dft_physics::data::Hartree(input.options.cutoff_hartree),
                p.fractional,
            )
            .map(|s| s.count)
        })
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .min()
        .unwrap_or(0);
    if smallest_basis < bands {
        return Err(ScfError::InvalidInput(
            "reference NSCF: too many bands for a k basis",
        ));
    }
    let width = (bands + (bands / 10).max(4)).min(smallest_basis);
    let mut options = input.options.clone();
    options.bands = Some(width);
    options.grid_override = Some(dims);
    if options.dual_grid_active()
        && let Some(f) = frozen
    {
        options.smooth_grid_override = Some(f.smooth_grid);
    }
    let cell = input.cell;
    let mut state = refstart::start_electronic(
        StartInput {
            options: &options,
            ..input
        },
        points,
        comm,
        false,
    )?;
    if state.grid.dims() != dims || state.pooled() || state.uspp.is_none() {
        return Err(ScfError::InvalidInput(
            "USPP/PAW NSCF: the k start does not reproduce the SCF dense grid",
        ));
    }
    let electrons = state.electrons;
    let occupied = ((electrons - 1e-8 * electrons).max(0.) / 2.).ceil() as usize;
    if bands < occupied + 4 {
        return Err(ScfError::InvalidInput("at least four empty bands required"));
    }
    let volume = cell.volume_bohr3();
    let charge = n.sum() * volume / n.len() as f64;
    if (charge - electrons).abs() > 1e-8 * electrons {
        return Err(ScfError::InvalidInput(
            "density charge does not match system",
        ));
    }
    // Total density on the owned field planes and V_eff = V_loc + V_Hxc.
    let offsets = state.common.fields.plane_offsets();
    let full: Vec<f64> = n.iter().copied().collect();
    let local: Vec<f64> = offsets.iter().map(|&i| full[i]).collect();
    let fields = super::map::cached_fields(
        &mut state.common,
        comm,
        cell,
        options.functional,
        &local,
        &mut None,
    )?;
    let potential: Vec<f64> = state
        .ionic
        .iter()
        .zip(&fields.hxc)
        .map(|(a, b)| a + b)
        .collect();
    drop(fields);
    // PAW: D^PAW at the frozen SCF occupancies.
    if let Some(rho) = paw_rho {
        let p = state
            .uspp
            .as_deref_mut()
            .and_then(|u| u.paw.as_mut())
            .ok_or(ScfError::InvalidInput("PAW NSCF: no PAW state"))?;
        if rho.len() != p.rho_in.len()
            || rho.iter().zip(&p.rho_in).any(|(a, b)| {
                a.len() != b.len() || a.iter().zip(b).any(|(x, y)| x.len() != y.len())
            })
            || rho.iter().flatten().flatten().any(|v| !v.is_finite())
        {
            return Err(ScfError::InvalidInput(
                "PAW NSCF: the frozen rho_ij layout disagrees with the projector table",
            ));
        }
        p.rho_in = rho.clone();
    }
    super::uspp::update_couplings(&mut state, comm, &[&potential])?;
    let mut average = [0.];
    comm.tree_sum_f64(&[potential.iter().sum::<f64>()], &mut average)
        .map_err(super::numerical)?;
    let v0 = average[0] / dims.iter().product::<usize>() as f64;
    let (op_dims, op_axis) = state.operator_field_layout();
    let op_potential = state.operator_potential(comm, potential)?;
    let (channels, q, min_overlap, class) = {
        let u = state.uspp.as_deref().expect("USPP state");
        (
            u.channels().to_vec(),
            u.q_blocks().to_vec(),
            u.report.min_overlap_eigenvalue,
            if u.paw.is_some() { "paw" } else { "ultrasoft" },
        )
    };
    let even = (electrons - electrons.round()).abs() <= 1e-10
        && (electrons.round() as usize).is_multiple_of(2);
    let mut becsum = vec![0.; channels.iter().map(|m| m * m).sum()];
    let mut spectra = Vec::with_capacity(points.len());
    let mut stats = Vec::with_capacity(points.len());
    let (mut soft, mut aug) = (Vec::new(), Vec::new());
    let mut max_defect = 0_f64;
    for (k, point) in points.iter().enumerate().take(state.blocks.len()) {
        let axis = state.blocks[k].operator.first_axis();
        let mut planes =
            crate::grid_dist::PlaneMap::new(op_dims, comm.rank(), comm.size(), op_axis, axis);
        let mut local = Vec::new();
        planes.a_to_b(comm, &op_potential, &mut local)?;
        let context =
            |e: ScfError| ScfError::Numerical(format!("reference USPP/PAW NSCF, k index {k}: {e}"));
        let u = state.uspp.as_deref_mut().expect("USPP state");
        let diagonal = super::uspp::prepare(u, k, &local, 1, v0).map_err(context)?;
        let basis_size = u.ops[k].global_len();
        if basis_size < bands {
            return Err(ScfError::InvalidInput(
                "reference NSCF: too many bands for a k basis",
            ));
        }
        // Ritz changes are only an inner stopping rule (as in the NC NSCF);
        // only the fresh generalized residual below accepts the bands.
        let mut davidson = ref_davidson::Options::new(width, f64::MIN_POSITIVE, width);
        davidson.return_hx = false;
        let mut vectors: ComplexMatrix = (*state.orbitals.0[k]).clone();
        let mut accepted = None;
        let mut worst = f64::NAN;
        for call in 1..=64 {
            let (solution, _) =
                super::uspp::solve(comm, u, k, &vectors, &diagonal, davidson).map_err(context)?;
            vectors = solution.eigenvectors;
            let mut requested = vectors.clone();
            requested.resize_columns(bands).map_err(super::numerical)?;
            let mut eigenvalues = solution.eigenvalues;
            eigenvalues.truncate(bands);
            let c = certify(comm, &mut u.ops[k], &requested, &eigenvalues, &channels, &q)
                .map_err(context)?;
            worst = c.residuals.iter().copied().fold(0., f64::max);
            if c.s_defect.is_nan() || c.s_defect > S_DEFECT_FAIL {
                return Err(context(ScfError::Numerical(format!(
                    "S-orthonormality defect {:e} above {S_DEFECT_FAIL:e}",
                    c.s_defect
                ))));
            }
            if eigenvalues.iter().all(|e| e.is_finite())
                && c.residuals.iter().all(|r| r.is_finite() && *r <= tolerance)
            {
                accepted = Some((eigenvalues, c, requested, call));
                break;
            }
        }
        let Some((eigenvalues, c, vectors, call)) = accepted else {
            return Err(context(ScfError::Numerical(format!(
                "unconverged generalized band residual after 64 calls: max {worst:e} Ha, requested {tolerance:e} Ha"
            ))));
        };
        max_defect = max_defect.max(c.s_defect);
        if even {
            let weight = 2. * point.weight;
            let weights: Vec<f64> = (0..bands)
                .map(|j| if j < occupied { weight } else { 0. })
                .collect();
            accumulate_becsum(&c.projections, &channels, &weights, &mut becsum)
                .map_err(|e| ScfError::Numerical(format!("USPP NSCF becsum: {e}")))?;
        }
        soft.push(c.soft_norm);
        aug.push(c.augmentation);
        spectra.push(Bands {
            eigenvalues,
            residuals: c.residuals,
            eigenvectors: vectors,
            rows: u.ops[k].local_rows().to_vec(),
        });
        stats.push(BandStats {
            basis_size,
            resumed: false,
            iterations: call,
            h_columns: 0,
        });
    }
    let insulator_becsum = even
        .then(|| unpack_blocks(&channels, &becsum))
        .transpose()
        .map_err(|e| ScfError::Numerical(format!("USPP NSCF becsum: {e}")))?;
    let insulator_augmentation_charge = insulator_becsum.as_ref().map(|b| {
        b.iter()
            .zip(&q)
            .map(|(r, q)| r.iter().zip(q).map(|(a, b)| a * b).sum::<f64>())
            .sum()
    });
    // In-run reproduction check at the SCF points (occupied bands).
    let scf_eigenvalue_max_deviation_ha = frozen.and_then(|f| {
        let same = f.scf_points.len() == points.len()
            && f.scf_points.iter().zip(points).all(|(a, b)| {
                a.weight.to_bits() == b.weight.to_bits()
                    && a.fractional
                        .iter()
                        .zip(&b.fractional)
                        .all(|(x, y)| x.to_bits() == y.to_bits())
            })
            && f.scf_eigenvalues.len() == points.len();
        same.then(|| {
            f.scf_eigenvalues
                .iter()
                .zip(&spectra)
                .map(|(s, b)| {
                    s.iter()
                        .zip(&b.eigenvalues)
                        .take(occupied)
                        .map(|(x, y)| (x - y).abs())
                        .fold(0., f64::max)
                })
                .fold(0., f64::max)
        })
    });
    let report = AugmentedNscfReport {
        class,
        ecutrho_ha: options.density_cutoff(),
        dense_grid: dims,
        smooth_grid: op_dims,
        min_overlap_eigenvalue: min_overlap,
        max_s_orthonormality_defect: max_defect,
        paw_rho_frozen: paw_rho.is_some(),
        band_soft_norm: vec![soft],
        band_augmentation: vec![aug],
        insulator_becsum,
        insulator_augmentation_charge,
        scf_augmentation_charge: frozen.map(|f| f.augmentation_charge),
        scf_eigenvalue_max_deviation_ha,
    };
    Ok(NscfResult {
        points: points.to_vec(),
        channels: vec![spectra],
        electrons,
        tolerance_hartree: tolerance,
        solver,
        stats: vec![stats],
        bases: state.blocks.iter().map(|b| b.basis.clone()).collect(),
        grid_dims: op_dims,
        augmented: Some(report),
    })
}
