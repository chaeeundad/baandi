//! MPI-distributed exact block-decomposed mixed-basis Hamiltonian
//! $H_{\mathrm{mixed}} = Q^\dagger H_{\mathrm{aug}} Q$ for intra-$k$ parallelism
//! across arbitrary communicator sizes (Issue #161).
//!
//! Design invariants:
//! - **Exactness**: Matches the augmentation-sphere reference $Q^\dagger H_{\mathrm{aug}} Q$
//!   to machine precision ($< 10^{-13}\,\mathrm{Ha}$) for any rank count $P \ge 1$,
//!   at both $\Gamma$ and non-$\Gamma$ $k$-points, on orthogonal and triclinic cells.
//! - **PW-PW block**: Delegated to [`DistributedComplexHamiltonian`] on the alias-free
//!   smooth $4 E_{\mathrm{cut,PW}}$ FFT grid (distributing PW rows, projectors, and FFTs).
//! - **AO-complement blocks ($H_{\mathrm{PW,AO}}, H_{\mathrm{AO,AO}}$)**:
//!   - Constant potential-independent $(T + V_{\mathrm{nl,aug}})\Psi_\chi$ precomputed
//!     once at setup in parallel across MPI ranks (`ao_row_start..ao_row_end`).
//!   - Real-space $\Psi_\chi(\mathbf{r})$ cached only on each rank's owned x-planes
//!     ($\sim 1/P$ memory per rank), with fail-closed collective realness detection.
//!   - Per-SCF $H_{\mathrm{AO,AO}}$ via L2-tiled real/complex GEMM on owned planes
//!     ($\sim 1/P$ flops + one tiny $N_{\mathrm{AO}}\times N_{\mathrm{AO}}$ `tree_sum_f64`).
//!   - Per-SCF $H_{\mathrm{PW,AO}}$ via `DistributedPairFft` pruned forward FFTs on
//!     owned planes (2-column real-pair packed at $\Gamma$, $\sim 1/P$ FFT work per rank)
//!     followed by a precomputed `alltoall_f64` remap directly into owned PW rows.

use crate::distributed_complex::DistributedComplexHamiltonian;
use crate::hamiltonian::{Hamiltonian, HamiltonianError, NonlocalOperator};
use crate::mixed_basis::{
    AO_PARSEVAL_TILE, AoRealTileScratch, HubbardMixedTerm, MixedBasisError,
    MixedBasisRefEigenSolve, MixedBasisSpace, PSI_CHI_REAL_CACHE_BUDGET_BYTES,
    TruncationForcePolicy, parallel_chunk_collect, pulay_forces_from_contractions,
    symmetrize_hermitian, validate_pulay_truncation,
};
use dft_basis::{FftGridSpec, GridTransfer, PlaneWaveBasis};
use dft_mpi::Collective;
use dft_numerics::linalg::{ComplexMatrix, GemmWorkspace, MatrixOp, gemm, hermitian_eigh};
use dft_numerics::pool::WorkerPool;
use dft_numerics::real::{RealGemmWorkspace, RealMatrix, RealOp};
use dft_numerics::{Fft3d, FftPlan3d, SpherePattern};
use dft_solvers::SolverError;
use dft_solvers::distributed_fft::DistributedPairFft;
use dft_solvers::ref_davidson::Options as RefDavidsonOptions;
use dft_solvers::ref_davidson_complex::{self, DistributedComplexOperator};
use ndarray::Array3;
use num_complex::Complex64;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

const DIST_AO_FFT_BATCH: usize = 8;

/// Sorted unique PW row indices owned by `rank` in `DistributedComplexHamiltonian` for `grid_pw`.
/// Callers can pass these directly to `NonlocalOperator::new_owned_rows_only_with_rule` so
/// `nl_pw` setup work and memory scale as `1 / ranks`.
pub fn owned_pw_rows_for_grid(
    grid_pw: &FftGridSpec,
    rank: usize,
    ranks: usize,
) -> Result<Vec<usize>, MixedBasisError> {
    let fft = DistributedPairFft::new_direct(grid_pw.dims(), grid_pw.g_to_fft(), rank, ranks)
        .map_err(|e| mpi_err(format!("owned_pw_rows_for_grid: {e}")))?;
    let mut rows = fft.local_positions().to_vec();
    rows.sort_unstable();
    rows.dedup();
    Ok(rows)
}

/// Contiguous augmentation-sphere row range owned by `rank` for distributed `nl_aug` setup/audit.
pub fn owned_aug_rows_range(n_aug: usize, rank: usize, ranks: usize) -> std::ops::Range<usize> {
    let counts = dft_mpi::block_counts(n_aug, ranks);
    let disps = dft_mpi::block_displacements(&counts);
    disps[rank]..disps[rank] + counts[rank]
}

/// Collectively agree a rank-local `Result` across all ranks in `comm` before entering
/// any subsequent collective, preventing deadlocks if only one rank encounters an error.
fn agree_mb_result<K: Collective, T>(
    comm: &K,
    local: Result<T, MixedBasisError>,
    context: &'static str,
) -> Result<T, MixedBasisError> {
    if comm.size() <= 1 {
        return local;
    }
    let mut err_count = [0.0_f64];
    comm.tree_sum_f64(&[f64::from(local.is_err())], &mut err_count)
        .map_err(|e| mpi_err(format!("{context} error agreement: {e}")))?;
    match local {
        Err(e) => Err(e),
        Ok(_) if err_count[0] != 0.0 => {
            Err(mpi_err(format!("{context} failed on another MPI rank")))
        }
        Ok(val) => Ok(val),
    }
}

/// Distributed nonlocal energy $\sum_{(b, w) \in \mathrm{active}} w \langle \psi_b | V_{\mathrm{nl,aug}} | \psi_b \rangle$
/// evaluated strictly on this rank's owned augmentation rows `aug_range` (`1 / ranks` work & RAM).
pub fn nonlocal_expectation_distributed<K: Collective>(
    comm: &K,
    nl_aug: &NonlocalOperator,
    aug_range: std::ops::Range<usize>,
    space: &MixedBasisSpace,
    u_mixed: &ComplexMatrix,
    active: &[(usize, f64)],
) -> Result<f64, MixedBasisError> {
    let p = nl_aug.projector_count();
    let m = active.len();
    if p == 0 || m == 0 {
        return Ok(0.0);
    }
    let local_n_aug = aug_range.len();
    let proj_local = agree_mb_result(
        comm,
        (|| -> Result<ComplexMatrix, MixedBasisError> {
            if local_n_aug == 0 {
                return Ok(ComplexMatrix::zeros(p, m)?);
            }
            let my_rows: Vec<usize> = aug_range.clone().collect();
            let beta_data = nl_aug.projector_rows(&my_rows)?;
            let beta = ComplexMatrix::new(local_n_aug, p, beta_data)?;

            // Lift ONLY this rank's owned augmentation rows of the active bands!
            let mut psi_owned = ComplexMatrix::zeros(local_n_aug, m)?;
            let n_pw = space.n_pw();
            let n_ao = space.n_ao_kept();
            let start = aug_range.start;
            let end = aug_range.end;

            // PW rows falling in aug_range.
            for (ipw, &iaug) in space.pw_to_aug().iter().enumerate() {
                if iaug >= start && iaug < end {
                    let loc_r = iaug - start;
                    for (j, &(b, _)) in active.iter().enumerate() {
                        psi_owned[(loc_r, j)] = u_mixed[(ipw, b)];
                    }
                }
            }
            // Complement rows falling in aug_range: chi_owned * u_ao_active.
            if n_ao > 0 {
                let mut comp_hits: Vec<(usize, usize)> = Vec::new();
                for (ic, &iaug) in space.comp_to_aug().iter().enumerate() {
                    if iaug >= start && iaug < end {
                        comp_hits.push((ic, iaug - start));
                    }
                }
                if !comp_hits.is_empty() {
                    let comp_range = space.comp_row_range();
                    if comp_hits
                        .iter()
                        .any(|&(ic, _)| ic < comp_range.start || ic >= comp_range.end)
                    {
                        return Err(MixedBasisError::Shape(
                            "nonlocal_expectation_distributed: comp_hits outside owned comp_row_range"
                                .into(),
                        ));
                    }
                    let mut u_ao = ComplexMatrix::zeros(n_ao, m)?;
                    for (j, &(b, _)) in active.iter().enumerate() {
                        u_ao.column_mut(j)
                            .copy_from_slice(&u_mixed.column(b)[n_pw..]);
                    }
                    let contiguous_full = space.is_comp_distributed()
                        && comp_hits.len() == comp_range.len()
                        && comp_hits[0].0 == comp_range.start
                        && comp_hits
                            .last()
                            .is_some_and(|&(ic, _)| ic + 1 == comp_range.end);
                    let comp_vals = if contiguous_full {
                        gemm(space.chi(), MatrixOp::Identity, &u_ao, MatrixOp::Identity)?
                    } else {
                        let mut chi_sub = ComplexMatrix::zeros(comp_hits.len(), n_ao)?;
                        for a in 0..n_ao {
                            let src = space.chi().column(a);
                            let dst = chi_sub.column_mut(a);
                            for (r, &(ic, _)) in comp_hits.iter().enumerate() {
                                dst[r] = src[ic - comp_range.start];
                            }
                        }
                        gemm(&chi_sub, MatrixOp::Identity, &u_ao, MatrixOp::Identity)?
                    };
                    for j in 0..m {
                        let src = comp_vals.column(j);
                        let dst = psi_owned.column_mut(j);
                        for (r, &(_, loc_r)) in comp_hits.iter().enumerate() {
                            dst[loc_r] = src[r];
                        }
                    }
                }
            }
            Ok(gemm(
                &beta,
                MatrixOp::Adjoint,
                &psi_owned,
                MatrixOp::Identity,
            )?)
        })(),
        "nonlocal_expectation_distributed",
    )?;

    let send_f: Vec<f64> = proj_local
        .as_slice()
        .iter()
        .flat_map(|z| [z.re, z.im])
        .collect();
    let mut recv_f = vec![0.0_f64; 2 * p * m];
    comm.tree_sum_f64(&send_f, &mut recv_f)
        .map_err(|e| mpi_err(format!("nonlocal_expectation tree_sum: {e}")))?;
    let proj_global: Vec<Complex64> = recv_f
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| Complex64::new(pair[0], pair[1]))
        .collect();
    let mut coupled = vec![Complex64::default(); p * m];
    nl_aug.couple_projections(&proj_global, &mut coupled)?;

    let mut total = 0.0_f64;
    for (j, &(_, w)) in active.iter().enumerate() {
        let p_col = &proj_global[j * p..(j + 1) * p];
        let d_col = &coupled[j * p..(j + 1) * p];
        let band_e: f64 = p_col
            .iter()
            .zip(d_col)
            .map(|(x, y)| (x.conj() * y).re)
            .sum();
        total += w * band_e;
    }
    Ok(total)
}

/// Lift only `aug_range` rows of `u_active` (`n_mixed × m`) into an owned `local_n_aug × m` matrix.
fn lift_owned_aug_rows(
    space: &MixedBasisSpace,
    u_active: &ComplexMatrix,
    aug_range: std::ops::Range<usize>,
) -> Result<ComplexMatrix, MixedBasisError> {
    let local_n_aug = aug_range.len();
    let m = u_active.cols();
    let mut psi_owned = ComplexMatrix::zeros(local_n_aug, m)?;
    if local_n_aug == 0 || m == 0 {
        return Ok(psi_owned);
    }
    let n_pw = space.n_pw();
    let n_ao = space.n_ao_kept();
    let start = aug_range.start;
    let end = aug_range.end;

    for (ipw, &iaug) in space.pw_to_aug().iter().enumerate() {
        if iaug >= start && iaug < end {
            let loc_r = iaug - start;
            for j in 0..m {
                psi_owned[(loc_r, j)] = u_active[(ipw, j)];
            }
        }
    }
    if n_ao > 0 {
        let mut comp_hits: Vec<(usize, usize)> = Vec::new();
        for (ic, &iaug) in space.comp_to_aug().iter().enumerate() {
            if iaug >= start && iaug < end {
                comp_hits.push((ic, iaug - start));
            }
        }
        if !comp_hits.is_empty() {
            let comp_range = space.comp_row_range();
            if comp_hits
                .iter()
                .any(|&(ic, _)| ic < comp_range.start || ic >= comp_range.end)
            {
                return Err(MixedBasisError::Shape(
                    "lift_owned_aug_rows: comp_hits outside owned comp_row_range".into(),
                ));
            }
            let mut u_ao = ComplexMatrix::zeros(n_ao, m)?;
            for j in 0..m {
                u_ao.column_mut(j)
                    .copy_from_slice(&u_active.column(j)[n_pw..]);
            }
            let contiguous_full = space.is_comp_distributed()
                && comp_hits.len() == comp_range.len()
                && comp_hits[0].0 == comp_range.start
                && comp_hits
                    .last()
                    .is_some_and(|&(ic, _)| ic + 1 == comp_range.end);
            let comp_vals = if contiguous_full {
                gemm(space.chi(), MatrixOp::Identity, &u_ao, MatrixOp::Identity)?
            } else {
                let mut chi_sub = ComplexMatrix::zeros(comp_hits.len(), n_ao)?;
                for a in 0..n_ao {
                    let src = space.chi().column(a);
                    let dst = chi_sub.column_mut(a);
                    for (r, &(ic, _)) in comp_hits.iter().enumerate() {
                        dst[r] = src[ic - comp_range.start];
                    }
                }
                gemm(&chi_sub, MatrixOp::Identity, &u_ao, MatrixOp::Identity)?
            };
            for j in 0..m {
                let src = comp_vals.column(j);
                let dst = psi_owned.column_mut(j);
                for (r, &(_, loc_r)) in comp_hits.iter().enumerate() {
                    dst[loc_r] = src[r];
                }
            }
        }
    }
    Ok(psi_owned)
}

/// Grouped-species nonlocal forces and input-atom-order analytic Pulay forces (Ha/Bohr).
pub type ForcePair = (Vec<[f64; 3]>, Vec<[f64; 3]>);

/// Distributed exact nonlocal (grouped species order) + analytic Pulay (input atom order)
/// forces at a single Bloch wavevector $\mathbf{k}$, evaluated with a row-distributed
/// augmentation-sphere [`NonlocalOperator`] (`aug_range` rows per rank, $1/P$ build time and
/// projector memory) and BLAS GEMM contractions for both nonlocal and Pulay terms.
///
/// Works identically for serial (`comm.size() == 1`) and MPI (`comm.size() > 1`) communicators,
/// matching `forces::nonlocal` + `pulay_forces_at_k` to machine precision ($< 10^{-13}\,\mathrm{Ha/Bohr}$).
#[allow(clippy::too_many_arguments)]
pub fn nonlocal_and_pulay_forces_at_k_distributed<K: Collective>(
    comm: &K,
    space: &MixedBasisSpace,
    basis_aug: &PlaneWaveBasis,
    grid_aug: FftGridSpec,
    v_eff: Array3<f64>,
    nl_aug_owned: &NonlocalOperator,
    aug_range: std::ops::Range<usize>,
    psi_aug: &ComplexMatrix,
    u_mixed: Option<&ComplexMatrix>,
    psi_matches_u: bool,
    eigenvalues: &[f64],
    occupations: &[f64],
    weight_k: f64,
    policy: TruncationForcePolicy,
    threads: usize,
    pool: Arc<WorkerPool>,
) -> Result<ForcePair, MixedBasisError> {
    let nb_total = psi_aug.cols();
    if psi_aug.rows() != space.n_aug()
        || basis_aug.momenta().len() != space.n_aug()
        || eigenvalues.len() != nb_total
        || occupations.len() != nb_total
        || aug_range.end > space.n_aug()
        || aug_range.start > aug_range.end
    {
        return Err(MixedBasisError::Shape(format!(
            "nonlocal_and_pulay_forces_at_k_distributed shape mismatch: psi={}x{}, n_aug={}, evals={}, occ={}, range={:?}",
            psi_aug.rows(),
            nb_total,
            space.n_aug(),
            eigenvalues.len(),
            occupations.len(),
            aug_range,
        )));
    }
    if let Some(u) = u_mixed
        && (u.rows() != space.n_mixed() || u.cols() != nb_total)
    {
        return Err(MixedBasisError::Shape(format!(
            "nonlocal_and_pulay_forces_at_k_distributed u_mixed shape mismatch: {}x{}, expected {}x{}",
            u.rows(),
            u.cols(),
            space.n_mixed(),
            nb_total,
        )));
    }
    if !weight_k.is_finite()
        || weight_k < 0.0
        || eigenvalues.iter().any(|x| !x.is_finite())
        || occupations.iter().any(|x| !x.is_finite() || *x < 0.0)
    {
        return Err(MixedBasisError::NonFinite(
            "nonlocal_and_pulay_forces_at_k_distributed received invalid weight, eigenvalue, or occupation"
                .into(),
        ));
    }

    let n_atoms_grouped = nl_aug_owned.atoms().len();
    let n_atoms_space = space.n_atoms();
    let active: Vec<usize> = occupations
        .iter()
        .enumerate()
        .filter_map(|(b, &f)| (f > 0.0).then_some(b))
        .collect();
    if active.is_empty() {
        return Ok((
            vec![[0.0_f64; 3]; n_atoms_grouped],
            vec![[0.0_f64; 3]; n_atoms_space],
        ));
    }

    // Validate truncation policy identically on all ranks before entering collectives.
    let dropped_active = if space.n_ao_raw() > 0 && !space.comp_to_aug().is_empty() {
        validate_pulay_truncation(space, policy)?
    } else {
        Vec::new()
    };

    let need_pulay = space.n_ao_kept() > 0 && !space.comp_to_aug().is_empty();
    let m = active.len();
    let p = nl_aug_owned.projector_count();
    let local_n_aug = aug_range.len();
    let n_ao_raw = space.n_ao_raw();
    let n_drop = dropped_active.len();

    let mut nl_grouped = vec![[0.0_f64; 3]; n_atoms_grouped];

    // Nonlocal force + V_nl contribution to Pulay contractions on owned augmentation rows.
    let mut proj_nl_global: Option<[ComplexMatrix; 3]> = None;
    let mut drop_nl_global: Option<ComplexMatrix> = None;

    if p > 0 {
        let local_nl_step = agree_mb_result(
            comm,
            (|| -> Result<(Option<ComplexMatrix>, ComplexMatrix), MixedBasisError> {
                if local_n_aug == 0 {
                    return Ok((None, ComplexMatrix::zeros(p, 4 * m)?));
                }
                let my_rows: Vec<usize> = aug_range.clone().collect();
                let beta_data = nl_aug_owned.projector_rows(&my_rows)?;
                let beta = ComplexMatrix::new(local_n_aug, p, beta_data)?;
                let momenta = basis_aug.momenta();

                let mut x_loc = ComplexMatrix::zeros(local_n_aug, 4 * m)?;
                for (j, &b) in active.iter().enumerate() {
                    let psi_col = psi_aug.column(b);
                    let dst0 = x_loc.column_mut(j);
                    dst0.copy_from_slice(&psi_col[aug_range.clone()]);
                    for axis in 0..3 {
                        let dst_a = x_loc.column_mut((1 + axis) * m + j);
                        for (r, g_idx) in aug_range.clone().enumerate() {
                            let q = momenta[g_idx].cartesian[axis];
                            let val = psi_col[g_idx];
                            // i * q * val = (-q * val.im, q * val.re)
                            dst_a[r] = Complex64::new(-q * val.im, q * val.re);
                        }
                    }
                }
                if x_loc
                    .as_slice()
                    .iter()
                    .any(|z| !z.re.is_finite() || !z.im.is_finite())
                {
                    return Err(MixedBasisError::NonFinite(
                        "nonlocal_and_pulay_forces_at_k_distributed received non-finite or overflowing local orbital"
                            .into(),
                    ));
                }
                let y_loc = gemm(&beta, MatrixOp::Adjoint, &x_loc, MatrixOp::Identity)?;
                if y_loc
                    .as_slice()
                    .iter()
                    .any(|z| !z.re.is_finite() || !z.im.is_finite())
                {
                    return Err(MixedBasisError::NonFinite(
                        "nonlocal_and_pulay_forces_at_k_distributed produced non-finite local projection"
                            .into(),
                    ));
                }
                Ok((Some(beta), y_loc))
            })(),
            "nonlocal_and_pulay_forces_at_k_distributed nl projections",
        )?;
        let (beta_opt, y_loc) = local_nl_step;

        let y_global = if comm.size() > 1 {
            let send_f: Vec<f64> = y_loc.as_slice().iter().flat_map(|z| [z.re, z.im]).collect();
            let mut recv_f = vec![0.0_f64; send_f.len()];
            comm.tree_sum_f64(&send_f, &mut recv_f)
                .map_err(|e| mpi_err(format!("nonlocal forces tree_sum: {e}")))?;
            let data: Vec<Complex64> = recv_f
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| Complex64::new(pair[0], pair[1]))
                .collect();
            ComplexMatrix::new(p, 4 * m, data)?
        } else {
            y_loc
        };

        let proj_global = &y_global.as_slice()[..p * m];
        let mut coupled = vec![Complex64::default(); p * m];
        nl_aug_owned.couple_projections(proj_global, &mut coupled)?;

        let mut offset = 0usize;
        for (ia, atom) in nl_aug_owned.atoms().iter().enumerate() {
            let nc = atom.channel_count();
            for (j, &b) in active.iter().enumerate() {
                let w_j = occupations[b] * weight_k;
                for pl in 0..nc {
                    let ch = offset + pl;
                    let weighted = coupled[j * p + ch];
                    for axis in 0..3 {
                        let deriv = y_global[(ch, (1 + axis) * m + j)];
                        nl_grouped[ia][axis] -= 2.0 * w_j * (deriv.conj() * weighted).re;
                    }
                }
            }
            offset += nc;
        }
        if nl_grouped.iter().flatten().any(|v| !v.is_finite()) {
            return Err(MixedBasisError::NonFinite(
                "nonlocal_and_pulay_forces_at_k_distributed produced non-finite nonlocal force"
                    .into(),
            ));
        }

        if need_pulay {
            // If psi_aug is not guaranteed to equal lift_block(u_mixed), compute coupled
            // projections from lifted u_active so Pulay matches pulay_forces_at_k exactly.
            let coupled_pulay_vec = if psi_matches_u && u_mixed.is_some() {
                coupled
            } else {
                let proj_lift_loc = agree_mb_result(
                    comm,
                    (|| -> Result<ComplexMatrix, MixedBasisError> {
                        if let Some(beta) = beta_opt.as_ref() {
                            let u_act = if let Some(u) = u_mixed {
                                let mut out = ComplexMatrix::zeros(u.rows(), m)?;
                                for (j, &b) in active.iter().enumerate() {
                                    out.column_mut(j).copy_from_slice(u.column(b));
                                }
                                out
                            } else {
                                let mut psi_act = ComplexMatrix::zeros(psi_aug.rows(), m)?;
                                for (j, &b) in active.iter().enumerate() {
                                    psi_act.column_mut(j).copy_from_slice(psi_aug.column(b));
                                }
                                space.project_block(&psi_act)?
                            };
                            let psi_owned = lift_owned_aug_rows(space, &u_act, aug_range.clone())?;
                            Ok(gemm(
                                beta,
                                MatrixOp::Adjoint,
                                &psi_owned,
                                MatrixOp::Identity,
                            )?)
                        } else {
                            Ok(ComplexMatrix::zeros(p, m)?)
                        }
                    })(),
                    "nonlocal_and_pulay_forces_at_k_distributed lifted nl projections",
                )?;
                let proj_lift_global = if comm.size() > 1 {
                    let send_f: Vec<f64> = proj_lift_loc
                        .as_slice()
                        .iter()
                        .flat_map(|z| [z.re, z.im])
                        .collect();
                    let mut recv_f = vec![0.0_f64; send_f.len()];
                    comm.tree_sum_f64(&send_f, &mut recv_f)
                        .map_err(|e| mpi_err(format!("pulay lifted nl tree_sum: {e}")))?;
                    recv_f
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|pair| Complex64::new(pair[0], pair[1]))
                        .collect::<Vec<_>>()
                } else {
                    proj_lift_loc.as_slice().to_vec()
                };
                let mut out = vec![Complex64::default(); p * m];
                nl_aug_owned.couple_projections(&proj_lift_global, &mut out)?;
                out
            };

            let nl_pulay_local = agree_mb_result(
                comm,
                (|| -> Result<([ComplexMatrix; 3], Option<ComplexMatrix>), MixedBasisError> {
                    let mut comp_hits: Vec<(usize, usize)> = Vec::new();
                    if beta_opt.is_some() {
                        let start = aug_range.start;
                        let end = aug_range.end;
                        for (ic, &iaug) in space.comp_to_aug().iter().enumerate() {
                            if iaug >= start && iaug < end {
                                comp_hits.push((ic, iaug - start));
                            }
                        }
                    }
                    if comp_hits.is_empty() {
                        let zeros = [
                            ComplexMatrix::zeros(n_ao_raw, m)?,
                            ComplexMatrix::zeros(n_ao_raw, m)?,
                            ComplexMatrix::zeros(n_ao_raw, m)?,
                        ];
                        let drop_z = if n_drop > 0 {
                            Some(ComplexMatrix::zeros(n_drop, m)?)
                        } else {
                            None
                        };
                        return Ok((zeros, drop_z));
                    }

                    let beta = beta_opt.as_ref().ok_or_else(|| {
                        MixedBasisError::Shape("missing owned beta for non-empty comp_hits".into())
                    })?;
                    let n_hits = comp_hits.len();
                    let mut beta_comp = ComplexMatrix::zeros(n_hits, p)?;
                    for col in 0..p {
                        let src = beta.column(col);
                        let dst = beta_comp.column_mut(col);
                        for (r, &(_, loc_r)) in comp_hits.iter().enumerate() {
                            dst[r] = src[loc_r];
                        }
                    }
                    let coupled_mat = ComplexMatrix::new(p, m, coupled_pulay_vec)?;
                    let h_nl_comp = gemm(
                        &beta_comp,
                        MatrixOp::Identity,
                        &coupled_mat,
                        MatrixOp::Identity,
                    )?;

                    let comp_range = space.comp_row_range();
                    if comp_hits
                        .iter()
                        .any(|&(ic, _)| ic < comp_range.start || ic >= comp_range.end)
                    {
                        return Err(MixedBasisError::Shape(
                            "pulay nl contractions: comp_hits outside owned comp_row_range".into(),
                        ));
                    }
                    let contiguous_full = space.is_comp_distributed()
                        && comp_hits.len() == comp_range.len()
                        && comp_hits[0].0 == comp_range.start
                        && comp_hits
                            .last()
                            .is_some_and(|&(ic, _)| ic + 1 == comp_range.end);
                    let phi_sub_owned;
                    let phi_ref: &ComplexMatrix = if contiguous_full {
                        space.phi_comp()
                    } else {
                        let mut phi_sub = ComplexMatrix::zeros(n_hits, n_ao_raw)?;
                        for mu in 0..n_ao_raw {
                            let src = space.phi_comp().column(mu);
                            let dst = phi_sub.column_mut(mu);
                            for (r, &(ic, _)) in comp_hits.iter().enumerate() {
                                dst[r] = src[ic - comp_range.start];
                            }
                        }
                        phi_sub_owned = phi_sub;
                        &phi_sub_owned
                    };

                    let comp_momenta = space.comp_momenta();
                    let mut q_h = ComplexMatrix::zeros(n_hits, m)?;
                    let mut proj_vec = Vec::with_capacity(3);
                    for axis in [0usize, 1, 2] {
                        for j in 0..m {
                            let src = h_nl_comp.column(j);
                            let dst = q_h.column_mut(j);
                            for (r, &(ic, _)) in comp_hits.iter().enumerate() {
                                dst[r] = src[r] * comp_momenta[ic][axis];
                            }
                        }
                        proj_vec.push(gemm(phi_ref, MatrixOp::Adjoint, &q_h, MatrixOp::Identity)?);
                    }
                    let proj_arr: [ComplexMatrix; 3] = proj_vec.try_into().map_err(|_| {
                        MixedBasisError::Shape("pulay nl axis count mismatch".into())
                    })?;

                    let drop_nl = if n_drop > 0 {
                        let mut v_drop = ComplexMatrix::zeros(n_ao_raw, n_drop)?;
                        for (jb, &b) in dropped_active.iter().enumerate() {
                            v_drop
                                .column_mut(jb)
                                .copy_from_slice(space.v_all().column(b));
                        }
                        let psi_drop_sub =
                            gemm(phi_ref, MatrixOp::Identity, &v_drop, MatrixOp::Identity)?;
                        Some(gemm(
                            &psi_drop_sub,
                            MatrixOp::Adjoint,
                            &h_nl_comp,
                            MatrixOp::Identity,
                        )?)
                    } else {
                        None
                    };
                    Ok((proj_arr, drop_nl))
                })(),
                "nonlocal_and_pulay_forces_at_k_distributed pulay nl contractions",
            )?;

            if comm.size() > 1 {
                let block_len = n_ao_raw * m;
                let drop_len = n_drop * m;
                let total_c = 3 * block_len + drop_len;
                let mut send_f = Vec::with_capacity(2 * total_c);
                for mat in &nl_pulay_local.0 {
                    for z in mat.as_slice() {
                        send_f.push(z.re);
                        send_f.push(z.im);
                    }
                }
                if let Some(dmat) = nl_pulay_local.1.as_ref() {
                    for z in dmat.as_slice() {
                        send_f.push(z.re);
                        send_f.push(z.im);
                    }
                }
                let mut recv_f = vec![0.0_f64; send_f.len()];
                comm.tree_sum_f64(&send_f, &mut recv_f)
                    .map_err(|e| mpi_err(format!("pulay nl contractions tree_sum: {e}")))?;
                let recv_c: Vec<Complex64> = recv_f
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| Complex64::new(pair[0], pair[1]))
                    .collect();
                let p0 = ComplexMatrix::new(n_ao_raw, m, recv_c[..block_len].to_vec())?;
                let p1 =
                    ComplexMatrix::new(n_ao_raw, m, recv_c[block_len..2 * block_len].to_vec())?;
                let p2 =
                    ComplexMatrix::new(n_ao_raw, m, recv_c[2 * block_len..3 * block_len].to_vec())?;
                proj_nl_global = Some([p0, p1, p2]);
                if n_drop > 0 {
                    drop_nl_global = Some(ComplexMatrix::new(
                        n_drop,
                        m,
                        recv_c[3 * block_len..].to_vec(),
                    )?);
                }
            } else {
                proj_nl_global = Some(nl_pulay_local.0);
                drop_nl_global = nl_pulay_local.1;
            }
        }
    }

    if !need_pulay {
        return Ok((nl_grouped, vec![[0.0_f64; 3]; n_atoms_space]));
    }
    if space.is_comp_distributed() && (u_mixed.is_none() || !psi_matches_u) {
        return Err(MixedBasisError::Shape(
            "nonlocal_and_pulay_forces_at_k_distributed with row-distributed space requires u_mixed and psi_matches_u"
                .into(),
        ));
    }

    // Band-distributed kinetic + local (T + V_loc - eps) Pulay contractions + assembly.
    let counts = dft_mpi::block_counts(m, comm.size());
    let disps = dft_mpi::block_displacements(&counts);
    let band_start = disps[comm.rank()];
    let nb_mine = counts[comm.rank()];
    let band_end = band_start + nb_mine;

    let local_pulay = if space.is_comp_distributed() {
        let comp_range = space.comp_row_range();
        let rank_comp_counts = space.comp_rank_counts().ok_or_else(|| {
            MixedBasisError::Shape("row-distributed space missing comp_rank_counts".into())
        })?;
        let comp_disps = dft_mpi::block_displacements(rank_comp_counts);
        let local_n_comp = comp_range.len();

        // Step 1: Each rank applies (T + V_loc - eps) to its owned bands.
        let band_data = agree_mb_result(
            comm,
            (|| -> Result<Option<(ComplexMatrix, Vec<f64>, ComplexMatrix)>, MixedBasisError> {
                if nb_mine == 0 {
                    return Ok(None);
                }
                let mine = &active[band_start..band_end];
                let mut eval_mine = Vec::with_capacity(nb_mine);
                let mut occ_mine = Vec::with_capacity(nb_mine);
                for &b in mine {
                    eval_mine.push(eigenvalues[b]);
                    occ_mine.push(occupations[b]);
                }
                let u = u_mixed.expect("checked above");
                let mut u_mine = ComplexMatrix::zeros(u.rows(), nb_mine)?;
                for (loc, &b) in mine.iter().enumerate() {
                    u_mine.column_mut(loc).copy_from_slice(u.column(b));
                }
                if u_mine
                    .as_slice()
                    .iter()
                    .any(|z| !z.re.is_finite() || !z.im.is_finite())
                {
                    return Err(MixedBasisError::NonFinite(
                        "nonlocal_and_pulay_forces_at_k_distributed received non-finite u_mixed"
                            .into(),
                    ));
                }
                let mut psi_mine = ComplexMatrix::zeros(psi_aug.rows(), nb_mine)?;
                for (loc, &b) in mine.iter().enumerate() {
                    psi_mine.column_mut(loc).copy_from_slice(psi_aug.column(b));
                }
                let empty_nl = NonlocalOperator::new(basis_aug, 1.0, &[])?;
                let ham_local = Hamiltonian::new_with_grid(basis_aug, grid_aug, v_eff, empty_nl)?
                    .with_band_pool(threads, pool)?;
                let mut h_loc_mine = ComplexMatrix::zeros(psi_mine.rows(), nb_mine)?;
                ham_local
                    .apply_local_block(&psi_mine, &mut h_loc_mine)
                    .map_err(|e| MixedBasisError::Shape(format!("pulay apply_local_block: {e}")))?;

                let n_comp = space.comp_to_aug().len();
                let mut r_loc_comp = ComplexMatrix::zeros(n_comp, nb_mine)?;
                for (loc, &eps) in eval_mine.iter().enumerate() {
                    let psi_col = psi_mine.column(loc);
                    let h_col = h_loc_mine.column(loc);
                    let r_col = r_loc_comp.column_mut(loc);
                    for (ic, &iaug) in space.comp_to_aug().iter().enumerate() {
                        r_col[ic] = h_col[iaug] - eps * psi_col[iaug];
                    }
                }
                Ok(Some((u_mine, occ_mine, r_loc_comp)))
            })(),
            "nonlocal_and_pulay_forces_at_k_distributed row-dist local residual",
        )?;

        // Step 2: Transpose r_loc_comp (n_comp × nb_mine) -> r_owned (local_n_comp × m) via alltoall.
        let ranks = comm.size();
        let max_c = rank_comp_counts.iter().copied().max().unwrap_or(0);
        let max_b = counts.iter().copied().max().unwrap_or(0);
        let blk = 2 * max_c * max_b;
        let mut r_owned = ComplexMatrix::zeros(local_n_comp, m)?;
        if blk > 0 {
            let mut send = vec![0.0_f64; ranks * blk];
            if let Some((_, _, ref r_loc_comp)) = band_data {
                for q in 0..ranks {
                    let c_q = rank_comp_counts[q];
                    let c_disp = comp_disps[q];
                    if c_q == 0 {
                        continue;
                    }
                    let base = q * blk;
                    for loc in 0..nb_mine {
                        let col = r_loc_comp.column(loc);
                        let dst = &mut send[base + 2 * loc * c_q..base + 2 * (loc + 1) * c_q];
                        for (i, z) in col[c_disp..c_disp + c_q].iter().enumerate() {
                            dst[2 * i] = z.re;
                            dst[2 * i + 1] = z.im;
                        }
                    }
                }
            }
            let mut recv = vec![0.0_f64; ranks * blk];
            comm.alltoall_f64(&send, blk, &mut recv)
                .map_err(|e| mpi_err(format!("pulay r_loc_comp alltoall: {e}")))?;
            if local_n_comp > 0 {
                for src in 0..ranks {
                    let b_src = counts[src];
                    let b_disp = disps[src];
                    let base = src * blk;
                    for loc in 0..b_src {
                        let dst = r_owned.column_mut(b_disp + loc);
                        let slice = &recv
                            [base + 2 * loc * local_n_comp..base + 2 * (loc + 1) * local_n_comp];
                        for (d, pair) in dst.iter_mut().zip(slice.as_chunks::<2>().0) {
                            *d = Complex64::new(pair[0], pair[1]);
                        }
                    }
                }
            }
        }

        // Step 3: Contract locally against owned rows of phi_comp and reduce (tiny n_ao × m).
        type RowDistPulayPartial = (
            [ComplexMatrix; 3],
            Option<ComplexMatrix>,
            Option<[ComplexMatrix; 3]>,
        );
        let (proj_loc_partial, drop_loc_partial, m_alpha_partial) = agree_mb_result(
            comm,
            (|| -> Result<RowDistPulayPartial, MixedBasisError> {
                if local_n_comp == 0 {
                    let zeros = [
                        ComplexMatrix::zeros(n_ao_raw, m)?,
                        ComplexMatrix::zeros(n_ao_raw, m)?,
                        ComplexMatrix::zeros(n_ao_raw, m)?,
                    ];
                    let drop_z = if n_drop > 0 {
                        Some(ComplexMatrix::zeros(n_drop, m)?)
                    } else {
                        None
                    };
                    let m_z = if n_drop > 0 {
                        Some([
                            ComplexMatrix::zeros(n_ao_raw, n_ao_raw)?,
                            ComplexMatrix::zeros(n_ao_raw, n_ao_raw)?,
                            ComplexMatrix::zeros(n_ao_raw, n_ao_raw)?,
                        ])
                    } else {
                        None
                    };
                    return Ok((zeros, drop_z, m_z));
                }
                let comp_momenta = &space.comp_momenta()[comp_range.clone()];
                let mut q_r = ComplexMatrix::zeros(local_n_comp, m)?;
                let mut proj_vec = Vec::with_capacity(3);
                for axis in [0usize, 1, 2] {
                    for b in 0..m {
                        let r_col = r_owned.column(b);
                        let dst = q_r.column_mut(b);
                        for ic in 0..local_n_comp {
                            dst[ic] = r_col[ic] * comp_momenta[ic][axis];
                        }
                    }
                    proj_vec.push(gemm(
                        space.phi_comp(),
                        MatrixOp::Adjoint,
                        &q_r,
                        MatrixOp::Identity,
                    )?);
                }
                let proj_arr: [ComplexMatrix; 3] = proj_vec
                    .try_into()
                    .map_err(|_| MixedBasisError::Shape("pulay axis count mismatch".into()))?;
                let (drop_loc, m_loc) = if n_drop > 0 {
                    let mut v_drop = ComplexMatrix::zeros(n_ao_raw, n_drop)?;
                    for (jb, &b) in dropped_active.iter().enumerate() {
                        v_drop
                            .column_mut(jb)
                            .copy_from_slice(space.v_all().column(b));
                    }
                    let psi_drop = gemm(
                        space.phi_comp(),
                        MatrixOp::Identity,
                        &v_drop,
                        MatrixOp::Identity,
                    )?;
                    let drop_m = gemm(&psi_drop, MatrixOp::Adjoint, &r_owned, MatrixOp::Identity)?;
                    let mut q_phi = ComplexMatrix::zeros(local_n_comp, n_ao_raw)?;
                    let mut m_vec = Vec::with_capacity(3);
                    for axis in [0usize, 1, 2] {
                        for mu in 0..n_ao_raw {
                            let src = space.phi_comp().column(mu);
                            let dst = q_phi.column_mut(mu);
                            for ic in 0..local_n_comp {
                                dst[ic] = src[ic] * comp_momenta[ic][axis];
                            }
                        }
                        m_vec.push(gemm(
                            space.phi_comp(),
                            MatrixOp::Adjoint,
                            &q_phi,
                            MatrixOp::Identity,
                        )?);
                    }
                    let m_arr: [ComplexMatrix; 3] = m_vec
                        .try_into()
                        .map_err(|_| MixedBasisError::Shape("pulay m_alpha mismatch".into()))?;
                    (Some(drop_m), Some(m_arr))
                } else {
                    (None, None)
                };
                Ok((proj_arr, drop_loc, m_loc))
            })(),
            "nonlocal_and_pulay_forces_at_k_distributed row-dist phi_comp contraction",
        )?;

        let block_len = n_ao_raw * m;
        let drop_len = n_drop * m;
        let m_alpha_len = if n_drop > 0 { n_ao_raw * n_ao_raw } else { 0 };
        let mut send_f = Vec::with_capacity(2 * (3 * block_len + drop_len + 3 * m_alpha_len));
        for mat in &proj_loc_partial {
            for z in mat.as_slice() {
                send_f.push(z.re);
                send_f.push(z.im);
            }
        }
        if let Some(dmat) = drop_loc_partial.as_ref() {
            for z in dmat.as_slice() {
                send_f.push(z.re);
                send_f.push(z.im);
            }
        }
        if let Some(m_arr) = m_alpha_partial.as_ref() {
            for mat in m_arr {
                for z in mat.as_slice() {
                    send_f.push(z.re);
                    send_f.push(z.im);
                }
            }
        }
        let mut recv_f = vec![0.0_f64; send_f.len()];
        comm.tree_sum_f64(&send_f, &mut recv_f)
            .map_err(|e| mpi_err(format!("pulay row-dist contractions tree_sum: {e}")))?;
        let recv_c: Vec<Complex64> = recv_f
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| Complex64::new(pair[0], pair[1]))
            .collect();
        let proj_all = [
            ComplexMatrix::new(n_ao_raw, m, recv_c[..block_len].to_vec())?,
            ComplexMatrix::new(n_ao_raw, m, recv_c[block_len..2 * block_len].to_vec())?,
            ComplexMatrix::new(n_ao_raw, m, recv_c[2 * block_len..3 * block_len].to_vec())?,
        ];
        let mut off = 3 * block_len;
        let drop_all = if n_drop > 0 {
            let mat = ComplexMatrix::new(n_drop, m, recv_c[off..off + drop_len].to_vec())?;
            off += drop_len;
            Some(mat)
        } else {
            None
        };
        let m_alpha_all = if n_drop > 0 {
            Some([
                ComplexMatrix::new(n_ao_raw, n_ao_raw, recv_c[off..off + m_alpha_len].to_vec())?,
                ComplexMatrix::new(
                    n_ao_raw,
                    n_ao_raw,
                    recv_c[off + m_alpha_len..off + 2 * m_alpha_len].to_vec(),
                )?,
                ComplexMatrix::new(
                    n_ao_raw,
                    n_ao_raw,
                    recv_c[off + 2 * m_alpha_len..off + 3 * m_alpha_len].to_vec(),
                )?,
            ])
        } else {
            None
        };

        // Step 4: Assemble per-rank band slice of Pulay forces.
        agree_mb_result(
            comm,
            (|| -> Result<Vec<[f64; 3]>, MixedBasisError> {
                let Some((ref u_mine, ref occ_mine, _)) = band_data else {
                    return Ok(vec![[0.0_f64; 3]; n_atoms_space]);
                };
                let mut proj_vec = Vec::with_capacity(3);
                for axis in [0usize, 1, 2] {
                    let mut proj_axis = ComplexMatrix::zeros(n_ao_raw, nb_mine)?;
                    for loc in 0..nb_mine {
                        proj_axis
                            .column_mut(loc)
                            .copy_from_slice(proj_all[axis].column(band_start + loc));
                    }
                    if let Some(nl_axes) = proj_nl_global.as_ref() {
                        for loc in 0..nb_mine {
                            let nl_col = nl_axes[axis].column(band_start + loc);
                            let dst = proj_axis.column_mut(loc);
                            for mu in 0..n_ao_raw {
                                dst[mu] += nl_col[mu];
                            }
                        }
                    }
                    proj_vec.push(proj_axis);
                }
                let proj_axes: [ComplexMatrix; 3] = proj_vec
                    .try_into()
                    .map_err(|_| MixedBasisError::Shape("pulay axis count mismatch".into()))?;
                let drop_overlaps = if let Some(d_all) = drop_all.as_ref() {
                    let mut drop_mine = ComplexMatrix::zeros(n_drop, nb_mine)?;
                    for loc in 0..nb_mine {
                        drop_mine
                            .column_mut(loc)
                            .copy_from_slice(d_all.column(band_start + loc));
                    }
                    if let Some(nl_drop) = drop_nl_global.as_ref() {
                        for loc in 0..nb_mine {
                            let nl_col = nl_drop.column(band_start + loc);
                            let dst = drop_mine.column_mut(loc);
                            for jb in 0..n_drop {
                                dst[jb] += nl_col[jb];
                            }
                        }
                    }
                    Some(drop_mine)
                } else {
                    None
                };
                pulay_forces_from_contractions(
                    space,
                    u_mine,
                    occ_mine,
                    weight_k,
                    &dropped_active,
                    &proj_axes,
                    drop_overlaps.as_ref(),
                    m_alpha_all.as_ref(),
                )
            })(),
            "nonlocal_and_pulay_forces_at_k_distributed row-dist pulay assemble",
        )?
    } else {
        agree_mb_result(
            comm,
            (|| -> Result<Vec<[f64; 3]>, MixedBasisError> {
                if nb_mine == 0 {
                    return Ok(vec![[0.0_f64; 3]; n_atoms_space]);
                }
                let mine = &active[band_start..band_end];
                let mut eval_mine = Vec::with_capacity(nb_mine);
                let mut occ_mine = Vec::with_capacity(nb_mine);
                for &b in mine {
                    eval_mine.push(eigenvalues[b]);
                    occ_mine.push(occupations[b]);
                }

                let u_mine = if let Some(u) = u_mixed {
                    let mut out = ComplexMatrix::zeros(u.rows(), nb_mine)?;
                    for (loc, &b) in mine.iter().enumerate() {
                        out.column_mut(loc).copy_from_slice(u.column(b));
                    }
                    if out
                        .as_slice()
                        .iter()
                        .any(|z| !z.re.is_finite() || !z.im.is_finite())
                    {
                        return Err(MixedBasisError::NonFinite(
                            "nonlocal_and_pulay_forces_at_k_distributed received non-finite u_mixed"
                                .into(),
                        ));
                    }
                    out
                } else {
                    let mut psi_raw = ComplexMatrix::zeros(psi_aug.rows(), nb_mine)?;
                    for (loc, &b) in mine.iter().enumerate() {
                        psi_raw.column_mut(loc).copy_from_slice(psi_aug.column(b));
                    }
                    space.project_block(&psi_raw)?
                };

                let psi_mine = if psi_matches_u && u_mixed.is_some() {
                    let mut out = ComplexMatrix::zeros(psi_aug.rows(), nb_mine)?;
                    for (loc, &b) in mine.iter().enumerate() {
                        out.column_mut(loc).copy_from_slice(psi_aug.column(b));
                    }
                    out
                } else {
                    space.lift_block(&u_mine)?
                };

                let empty_nl = NonlocalOperator::new(basis_aug, 1.0, &[])?;
                let ham_local = Hamiltonian::new_with_grid(basis_aug, grid_aug, v_eff, empty_nl)?
                    .with_band_pool(threads, pool)?;
                let mut h_loc_mine = ComplexMatrix::zeros(psi_mine.rows(), nb_mine)?;
                ham_local
                    .apply_local_block(&psi_mine, &mut h_loc_mine)
                    .map_err(|e| MixedBasisError::Shape(format!("pulay apply_local_block: {e}")))?;

                let n_comp = space.comp_to_aug().len();
                let mut r_loc_comp = ComplexMatrix::zeros(n_comp, nb_mine)?;
                for (loc, &eps) in eval_mine.iter().enumerate() {
                    let psi_col = psi_mine.column(loc);
                    let h_col = h_loc_mine.column(loc);
                    let r_col = r_loc_comp.column_mut(loc);
                    for (ic, &iaug) in space.comp_to_aug().iter().enumerate() {
                        r_col[ic] = h_col[iaug] - eps * psi_col[iaug];
                    }
                }

                let comp_momenta = space.comp_momenta();
                let mut q_r = ComplexMatrix::zeros(n_comp, nb_mine)?;
                let mut proj_vec = Vec::with_capacity(3);
                for axis in [0usize, 1, 2] {
                    for loc in 0..nb_mine {
                        let r_col = r_loc_comp.column(loc);
                        let dst = q_r.column_mut(loc);
                        for ic in 0..n_comp {
                            dst[ic] = r_col[ic] * comp_momenta[ic][axis];
                        }
                    }
                    let mut proj_axis = gemm(
                        space.phi_comp(),
                        MatrixOp::Adjoint,
                        &q_r,
                        MatrixOp::Identity,
                    )?;
                    if let Some(nl_axes) = proj_nl_global.as_ref() {
                        for loc in 0..nb_mine {
                            let nl_col = nl_axes[axis].column(band_start + loc);
                            let dst = proj_axis.column_mut(loc);
                            for mu in 0..n_ao_raw {
                                dst[mu] += nl_col[mu];
                            }
                        }
                    }
                    proj_vec.push(proj_axis);
                }
                let proj_axes: [ComplexMatrix; 3] = proj_vec
                    .try_into()
                    .map_err(|_| MixedBasisError::Shape("pulay axis count mismatch".into()))?;

                let drop_overlaps = if n_drop > 0 {
                    let mut v_drop = ComplexMatrix::zeros(n_ao_raw, n_drop)?;
                    for (jb, &b) in dropped_active.iter().enumerate() {
                        v_drop
                            .column_mut(jb)
                            .copy_from_slice(space.v_all().column(b));
                    }
                    let psi_drop = gemm(
                        space.phi_comp(),
                        MatrixOp::Identity,
                        &v_drop,
                        MatrixOp::Identity,
                    )?;
                    let mut drop_mine = gemm(
                        &psi_drop,
                        MatrixOp::Adjoint,
                        &r_loc_comp,
                        MatrixOp::Identity,
                    )?;
                    if let Some(nl_drop) = drop_nl_global.as_ref() {
                        for loc in 0..nb_mine {
                            let nl_col = nl_drop.column(band_start + loc);
                            let dst = drop_mine.column_mut(loc);
                            for jb in 0..n_drop {
                                dst[jb] += nl_col[jb];
                            }
                        }
                    }
                    Some(drop_mine)
                } else {
                    None
                };

                pulay_forces_from_contractions(
                    space,
                    &u_mine,
                    &occ_mine,
                    weight_k,
                    &dropped_active,
                    &proj_axes,
                    drop_overlaps.as_ref(),
                    None,
                )
            })(),
            "nonlocal_and_pulay_forces_at_k_distributed pulay local",
        )?
    };

    let pulay_global = if comm.size() > 1 {
        let mut send_f = Vec::with_capacity(3 * n_atoms_space);
        for f in &local_pulay {
            send_f.extend_from_slice(f);
        }
        let mut recv_f = vec![0.0_f64; 3 * n_atoms_space];
        comm.tree_sum_f64(&send_f, &mut recv_f)
            .map_err(|e| mpi_err(format!("pulay forces tree_sum: {e}")))?;
        let mut out = vec![[0.0_f64; 3]; n_atoms_space];
        for (i, slot) in out.iter_mut().enumerate() {
            slot.copy_from_slice(&recv_f[3 * i..3 * (i + 1)]);
        }
        out
    } else {
        local_pulay
    };

    Ok((nl_grouped, pulay_global))
}

fn mpi_err(msg: impl std::fmt::Display) -> MixedBasisError {
    MixedBasisError::Shape(format!("distributed mixed_basis: {msg}"))
}

fn plane_offsets_of(fft: &DistributedPairFft) -> Vec<usize> {
    let nz = fft.shape()[2];
    (0..fft.plane_count())
        .flat_map(|i| {
            (0..fft.rows()).flat_map(move |y| {
                let start = fft.grid_start(i, y);
                start..start + nz
            })
        })
        .collect()
}

/// Exchange per-rank `usize` slices across all ranks in `comm` (exact up to $2^{53}$).
fn allgather_usize_slices<K: Collective>(
    comm: &K,
    local: &[usize],
) -> Result<Vec<Vec<usize>>, MixedBasisError> {
    let ranks = comm.size();
    let len_counts = vec![1usize; ranks];
    let mut all_lens_f = vec![0.0_f64; ranks];
    comm.allgatherv_f64(&[local.len() as f64], &len_counts, &mut all_lens_f)
        .map_err(|e| mpi_err(format!("allgather lengths: {e}")))?;
    let counts: Vec<usize> = all_lens_f.iter().map(|&v| v as usize).collect();
    let total: usize = counts.iter().sum();
    let send_f: Vec<f64> = local.iter().map(|&v| v as f64).collect();
    let mut recv_f = vec![0.0_f64; total];
    comm.allgatherv_f64(&send_f, &counts, &mut recv_f)
        .map_err(|e| mpi_err(format!("allgather indices: {e}")))?;
    let mut out = Vec::with_capacity(ranks);
    let mut off = 0usize;
    for c in counts {
        out.push(recv_f[off..off + c].iter().map(|&v| v as usize).collect());
        off += c;
    }
    Ok(out)
}

/// Compute global maximum of a non-negative `usize` across all ranks.
fn allreduce_max_usize<K: Collective>(comm: &K, local: usize) -> Result<usize, MixedBasisError> {
    let ranks = comm.size();
    let counts = vec![1usize; ranks];
    let mut all = vec![0.0_f64; ranks];
    comm.allgatherv_f64(&[local as f64], &counts, &mut all)
        .map_err(|e| mpi_err(format!("allreduce max: {e}")))?;
    Ok(all.into_iter().fold(0usize, |acc, v| acc.max(v as usize)))
}

/// Precomputed `alltoall_f64` redistribution plan from `aug_pw_fft.local_positions()`
/// to `dist_pw.local_rows()`, supporting both general complex columns and exact
/// 2-column real-pair unpacking at inversion-symmetric ($\Gamma$) spheres.
struct AoRemapPlan {
    ranks: usize,
    aug_local_len: usize,
    /// `send_pos[q]`: local indices in `aug_pw_fft` to send to `dist_pw` owner `q`.
    send_pos: Vec<Vec<usize>>,
    /// `recv_pos[q]`: destination local PW rows on this rank for data arriving from rank `q`.
    recv_pos: Vec<Vec<usize>>,
    max_pos: usize,
    /// Present when `is_real` and the PW sphere is inversion-symmetric (`-G` in PW sphere).
    neg: Option<AoNegRemap>,
}

struct AoNegRemap {
    send_neg: Vec<Vec<usize>>,
    recv_neg: Vec<Vec<usize>>,
    max_neg: usize,
}

impl AoRemapPlan {
    fn new<K: Collective>(
        comm: &K,
        pw_rows_by_rank: &[Vec<usize>],
        aug_rows_by_rank: &[Vec<usize>],
        pw_aug_fft_indices: &[[usize; 3]],
        aug_dims: [usize; 3],
        is_real: bool,
    ) -> Result<Self, MixedBasisError> {
        let ranks = comm.size();
        let rank = comm.rank();
        let n_pw = pw_aug_fft_indices.len();

        let mut pw_owner = vec![0usize; n_pw];
        let mut pw_local = vec![0usize; n_pw];
        for (r, rows) in pw_rows_by_rank.iter().enumerate() {
            for (loc, &ipw) in rows.iter().enumerate() {
                pw_owner[ipw] = r;
                pw_local[ipw] = loc;
            }
        }

        // Build exact pos send/recv lists on this rank.
        let mut send_pos = vec![Vec::new(); ranks];
        for (aug_loc, &ipw) in aug_rows_by_rank[rank].iter().enumerate() {
            send_pos[pw_owner[ipw]].push(aug_loc);
        }
        let mut recv_pos = vec![Vec::new(); ranks];
        for (src_r, src_rows) in aug_rows_by_rank.iter().enumerate() {
            for &ipw in src_rows {
                if pw_owner[ipw] == rank {
                    recv_pos[src_r].push(pw_local[ipw]);
                }
            }
        }
        let local_max_pos = send_pos.iter().map(Vec::len).max().unwrap_or(0);
        let max_pos = allreduce_max_usize(comm, local_max_pos)?;

        // Check exact PW sphere inversion symmetry for Gamma 2-column real-pair packing.
        let neg = if is_real {
            let mut idx_to_ipw: HashMap<[usize; 3], usize> = HashMap::with_capacity(n_pw);
            for (ipw, &idx) in pw_aug_fft_indices.iter().enumerate() {
                idx_to_ipw.insert(idx, ipw);
            }
            let mut neg_of = Vec::with_capacity(n_pw);
            let mut inv_ok = true;
            for &[i, j, k] in pw_aug_fft_indices {
                let neg_idx = [
                    if i == 0 { 0 } else { aug_dims[0] - i },
                    if j == 0 { 0 } else { aug_dims[1] - j },
                    if k == 0 { 0 } else { aug_dims[2] - k },
                ];
                if let Some(&ipw_neg) = idx_to_ipw.get(&neg_idx) {
                    neg_of.push(ipw_neg);
                } else {
                    inv_ok = false;
                    break;
                }
            }
            if inv_ok {
                // `aug_loc` holds Z(g) where `g = ipw_neg`. It serves as Z(-G) for `ipw = neg_of[g]`.
                let mut send_neg = vec![Vec::new(); ranks];
                for (aug_loc, &g) in aug_rows_by_rank[rank].iter().enumerate() {
                    let target_ipw = neg_of[g];
                    send_neg[pw_owner[target_ipw]].push(aug_loc);
                }
                let mut recv_neg = vec![Vec::new(); ranks];
                for (src_r, src_rows) in aug_rows_by_rank.iter().enumerate() {
                    for &g in src_rows {
                        let target_ipw = neg_of[g];
                        if pw_owner[target_ipw] == rank {
                            recv_neg[src_r].push(pw_local[target_ipw]);
                        }
                    }
                }
                let local_max_neg = send_neg.iter().map(Vec::len).max().unwrap_or(0);
                let max_neg = allreduce_max_usize(comm, local_max_neg)?;
                Some(AoNegRemap {
                    send_neg,
                    recv_neg,
                    max_neg,
                })
            } else {
                None
            }
        } else {
            None
        };

        Ok(Self {
            ranks,
            aug_local_len: aug_rows_by_rank[rank].len(),
            send_pos,
            recv_pos,
            max_pos,
            neg,
        })
    }

    fn has_neg(&self) -> bool {
        self.neg.is_some()
    }

    fn exchange_side<K: Collective>(
        comm: &K,
        ranks: usize,
        aug_local_len: usize,
        send_lists: &[Vec<usize>],
        max_len: usize,
        aug_batch: &[Complex64],
        n_cols: usize,
    ) -> Result<Vec<f64>, MixedBasisError> {
        let block = max_len * n_cols * 2;
        if block == 0 {
            return Ok(Vec::new());
        }
        let mut send_buf = vec![0.0_f64; ranks * block];
        for (q, list) in send_lists.iter().enumerate() {
            let base = q * block;
            for (slot, &aug_i) in list.iter().enumerate() {
                for c in 0..n_cols {
                    let z = aug_batch[c * aug_local_len + aug_i];
                    let off = base + (slot * n_cols + c) * 2;
                    send_buf[off] = z.re;
                    send_buf[off + 1] = z.im;
                }
            }
        }
        let mut recv_buf = vec![0.0_f64; ranks * block];
        comm.alltoall_f64(&send_buf, block, &mut recv_buf)
            .map_err(|e| mpi_err(format!("AO remap alltoall: {e}")))?;
        Ok(recv_buf)
    }

    #[allow(clippy::too_many_arguments)]
    fn unpack_complex<K: Collective>(
        &self,
        comm: &K,
        aug_batch: &[Complex64],
        n_cols: usize,
        col_start: usize,
        h0_pw_ao_owned: &ComplexMatrix,
        h_pw_ao_owned: &mut ComplexMatrix,
    ) -> Result<(), MixedBasisError> {
        let block = self.max_pos * n_cols * 2;
        if block == 0 {
            return Ok(());
        }
        let recv = Self::exchange_side(
            comm,
            self.ranks,
            self.aug_local_len,
            &self.send_pos,
            self.max_pos,
            aug_batch,
            n_cols,
        )?;
        for (src, list) in self.recv_pos.iter().enumerate() {
            let base = src * block;
            for (slot, &dst_row) in list.iter().enumerate() {
                for c in 0..n_cols {
                    let off = base + (slot * n_cols + c) * 2;
                    let z = Complex64::new(recv[off], recv[off + 1]);
                    let a = col_start + c;
                    h_pw_ao_owned[(dst_row, a)] = z + h0_pw_ao_owned[(dst_row, a)];
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn unpack_real_pairs<K: Collective>(
        &self,
        comm: &K,
        aug_batch: &[Complex64],
        n_pairs: usize,
        col_start: usize,
        n_ao: usize,
        h0_pw_ao_owned: &ComplexMatrix,
        h_pw_ao_owned: &mut ComplexMatrix,
    ) -> Result<(), MixedBasisError> {
        let neg = self
            .neg
            .as_ref()
            .ok_or_else(|| mpi_err("unpack_real_pairs called without neg remap"))?;
        let block_p = self.max_pos * n_pairs * 2;
        let block_n = neg.max_neg * n_pairs * 2;
        let recv_p = Self::exchange_side(
            comm,
            self.ranks,
            self.aug_local_len,
            &self.send_pos,
            self.max_pos,
            aug_batch,
            n_pairs,
        )?;
        let recv_n = Self::exchange_side(
            comm,
            self.ranks,
            self.aug_local_len,
            &neg.send_neg,
            neg.max_neg,
            aug_batch,
            n_pairs,
        )?;
        let local_n_pw = h_pw_ao_owned.rows();
        let mut zp_buf = vec![Complex64::default(); local_n_pw * n_pairs];
        let mut zm_buf = vec![Complex64::default(); local_n_pw * n_pairs];
        if block_p > 0 {
            for (src, list) in self.recv_pos.iter().enumerate() {
                let base = src * block_p;
                for (slot, &dst_row) in list.iter().enumerate() {
                    for p in 0..n_pairs {
                        let off = base + (slot * n_pairs + p) * 2;
                        zp_buf[dst_row * n_pairs + p] =
                            Complex64::new(recv_p[off], recv_p[off + 1]);
                    }
                }
            }
        }
        if block_n > 0 {
            for (src, list) in neg.recv_neg.iter().enumerate() {
                let base = src * block_n;
                for (slot, &dst_row) in list.iter().enumerate() {
                    for p in 0..n_pairs {
                        let off = base + (slot * n_pairs + p) * 2;
                        zm_buf[dst_row * n_pairs + p] =
                            Complex64::new(recv_n[off], recv_n[off + 1]);
                    }
                }
            }
        }
        for p in 0..n_pairs {
            let a0 = col_start + 2 * p;
            let a1 = a0 + 1;
            if a1 < n_ao {
                for dst_row in 0..local_n_pw {
                    let zp = zp_buf[dst_row * n_pairs + p];
                    let zm = zm_buf[dst_row * n_pairs + p].conj();
                    let f0 = Complex64::new(0.5 * (zp.re + zm.re), 0.5 * (zp.im + zm.im));
                    let f1 = Complex64::new(0.5 * (zp.im - zm.im), 0.5 * (zm.re - zp.re));
                    h_pw_ao_owned[(dst_row, a0)] = f0 + h0_pw_ao_owned[(dst_row, a0)];
                    h_pw_ao_owned[(dst_row, a1)] = f1 + h0_pw_ao_owned[(dst_row, a1)];
                }
            } else {
                for dst_row in 0..local_n_pw {
                    let zp = zp_buf[dst_row * n_pairs + p];
                    h_pw_ao_owned[(dst_row, a0)] = zp + h0_pw_ao_owned[(dst_row, a0)];
                }
            }
        }
        Ok(())
    }
}

enum DistAoRealValues {
    /// Gamma-exact real storage on owned x-planes (`plane_points × n_ao`, ~1/P memory).
    Real(RealMatrix),
    /// General complex storage on owned x-planes (`plane_points × n_ao`, ~1/P memory).
    Complex(ComplexMatrix),
}

struct DistributedAoRealCache {
    aug_pw_fft: DistributedPairFft,
    aug_plane_offsets: Vec<usize>,
    remap: AoRemapPlan,
    values: DistAoRealValues,
    tile_workers: Vec<Mutex<AoRealTileScratch>>,
}

struct DistributedAoBlockCache {
    /// Constant potential-independent coupling for owned PW rows (`local_n_pw × n_ao`).
    h0_pw_ao_owned: ComplexMatrix,
    /// Constant potential-independent AO block (`n_ao × n_ao`).
    h0_ao_ao: ComplexMatrix,
    /// Current exact coupling block for owned PW rows (`local_n_pw × n_ao`).
    h_pw_ao_owned: ComplexMatrix,
    /// Current exact Hermitian AO block (`n_ao × n_ao`).
    h_ao_ao: ComplexMatrix,
    /// Current exact AO block rows owned by this rank (`local_n_ao × n_ao`).
    h_ao_ao_owned: ComplexMatrix,
    /// Distributed owned-plane real-space AO complement cache (None only if per-rank > 1 GB).
    real_cache: Option<DistributedAoRealCache>,
    /// Fallback metadata when `real_cache` is None: pruned FFT plans on this rank's AO columns.
    fallback_comp_indices: Vec<[usize; 3]>,
    fallback_pw_indices: Vec<[usize; 3]>,
}

struct SmoothRestriction {
    transfer: GridTransfer,
    fft_aug: FftPlan3d,
    fft_smooth: FftPlan3d,
    dense_real_c: Array3<Complex64>,
    dense_rec: Array3<Complex64>,
    smooth_rec: Array3<Complex64>,
    smooth_real_c: Array3<Complex64>,
}

/// Distributed solve outcome returned by [`DistributedMixedBasisHamiltonian::solve_reference_davidson`].
pub struct DistributedMixedBasisEigenSolve {
    pub eigenvalues: Vec<f64>,
    /// Distributed eigenvectors (`local_rows.len() × nbands`).
    pub eigenvectors_local: ComplexMatrix,
    /// Distributed $H X$ (`local_rows.len() × nbands`).
    pub hx_local: ComplexMatrix,
    pub residuals: Vec<f64>,
    pub converged: Vec<bool>,
    pub iterations: usize,
    pub h_columns: usize,
    pub restarts: usize,
}

/// MPI-distributed exact block-decomposed mixed-basis Hamiltonian
/// $H_{\mathrm{mixed}} = Q^\dagger H_{\mathrm{aug}} Q$.
pub struct DistributedMixedBasisHamiltonian {
    space: MixedBasisSpace,
    ranks: usize,
    dense_solver_max_dim: usize,
    dist_pw: DistributedComplexHamiltonian,
    dist_pw_plane_offsets: Vec<usize>,
    aug_dims: [usize; 3],
    smooth_restrict: Option<SmoothRestriction>,
    v_epoch: u64,
    v_mean: f64,
    ao_counts: Vec<usize>,
    ao_disps: Vec<usize>,
    ao_row_start: usize,
    ao_row_end: usize,
    local_rows: Vec<usize>,
    all_local_rows: Vec<Vec<usize>>,
    pw_rows_by_rank: Vec<Vec<usize>>,
    pool: Arc<WorkerPool>,
    threads: usize,
    gemm_ws: GemmWorkspace,
    gemm_rows: usize,
    gemm_cols: usize,
    ao_cache: Option<DistributedAoBlockCache>,
    hubbard: Option<HubbardMixedTerm>,
}

impl DistributedMixedBasisHamiltonian {
    #[allow(clippy::too_many_arguments)]
    pub fn new<K: Collective>(
        comm: &K,
        basis_pw: &PlaneWaveBasis,
        grid_pw: &FftGridSpec,
        nl_pw: &NonlocalOperator,
        basis_aug: &PlaneWaveBasis,
        grid_aug: &FftGridSpec,
        nl_aug: &NonlocalOperator,
        density_basis_smooth: &PlaneWaveBasis,
        space: MixedBasisSpace,
        dense_solver_max_dim: usize,
        capacity: usize,
        threads: usize,
        pool: Arc<WorkerPool>,
    ) -> Result<Self, MixedBasisError> {
        let rank = comm.rank();
        let ranks = comm.size();
        let n_pw = space.n_pw();
        let n_aug = space.n_aug();
        let n_ao = space.n_ao_kept();

        if basis_aug.vectors().len() != n_aug {
            return Err(MixedBasisError::Shape(format!(
                "basis_aug len {} != space.n_aug() {n_aug}",
                basis_aug.vectors().len()
            )));
        }
        if basis_pw.vectors().len() != n_pw {
            return Err(MixedBasisError::Shape(format!(
                "basis_pw len {} != space.n_pw() {n_pw}",
                basis_pw.vectors().len()
            )));
        }

        // Verify exact 1-to-1 Miller ordering between basis_pw and basis_aug[pw_to_aug]
        // and algebraic zero-aliasing on smooth_dims.
        let pw_mom = basis_pw.momenta();
        let aug_mom = basis_aug.momenta();
        let mut min_m = [i32::MAX; 3];
        let mut max_m = [i32::MIN; 3];
        for (ipw, &iaug) in space.pw_to_aug().iter().enumerate() {
            if pw_mom[ipw].miller != aug_mom[iaug].miller {
                return Err(MixedBasisError::BasisNotNested(format!(
                    "basis_pw[{ipw}] miller {:?} != basis_aug[{iaug}] miller {:?}",
                    pw_mom[ipw].miller, aug_mom[iaug].miller
                )));
            }
            for a in 0..3 {
                min_m[a] = min_m[a].min(pw_mom[ipw].miller[a]);
                max_m[a] = max_m[a].max(pw_mom[ipw].miller[a]);
            }
        }

        let smooth_dims = grid_pw.dims();
        let aug_dims = grid_aug.dims();
        let smooth_restrict = if smooth_dims == aug_dims {
            None
        } else {
            if !pw_mom.is_empty() {
                for a in 0..3 {
                    let span = (i64::from(max_m[a]) - i64::from(min_m[a])) as usize;
                    if 2 * span + 1 > smooth_dims[a] {
                        return Err(MixedBasisError::Shape(format!(
                            "smooth FFT grid {:?} too small for alias-free PW convolution on axis {a} (need >= {})",
                            smooth_dims,
                            2 * span + 1
                        )));
                    }
                }
            }
            Some(SmoothRestriction {
                transfer: GridTransfer::new(density_basis_smooth, smooth_dims, aug_dims)?,
                fft_aug: FftPlan3d::new(aug_dims)?,
                fft_smooth: FftPlan3d::new(smooth_dims)?,
                dense_real_c: Array3::zeros(aug_dims),
                dense_rec: Array3::zeros(aug_dims),
                smooth_rec: Array3::zeros(smooth_dims),
                smooth_real_c: Array3::zeros(smooth_dims),
            })
        };

        let dist_pw = DistributedComplexHamiltonian::new_owned(
            basis_pw,
            grid_pw,
            nl_pw,
            capacity.max(1),
            rank,
            ranks,
            pool.clone(),
        )?;
        let dist_pw_plane_offsets = dist_pw.plane_offsets();
        let local_n_pw = dist_pw.local_rows().len();

        let ao_counts = dft_mpi::block_counts(n_ao, ranks);
        let ao_disps = dft_mpi::block_displacements(&ao_counts);
        let ao_row_start = ao_disps[rank];
        let ao_row_end = ao_row_start + ao_counts[rank];
        let local_n_ao = ao_counts[rank];

        let mut local_rows = Vec::with_capacity(local_n_pw + local_n_ao);
        local_rows.extend_from_slice(dist_pw.local_rows());
        for a in ao_row_start..ao_row_end {
            local_rows.push(n_pw + a);
        }
        let pw_rows_by_rank = allgather_usize_slices(comm, dist_pw.local_rows())?;
        let all_local_rows = allgather_usize_slices(comm, &local_rows)?;

        let gemm_rows = local_n_pw.max(n_ao).max(1);
        let gemm_cols = capacity.max(n_ao).max(1);
        let gemm_ws = GemmWorkspace::with_pool(gemm_rows, gemm_cols, threads.max(1), pool.clone())?;

        let ao_cache = if n_ao > 0 {
            // 1) Precompute constant H0_PW,AO = (V_nl_aug Psi_chi)_PW and
            //    H0_AO,AO = Psi_chi^† (T + V_nl_aug) Psi_chi using ONLY this rank's
            //    owned rows of nl_aug (aug_range) and nl_pw (dist_pw.local_rows())!
            //    Mathematically exact because basis_pw[ipw] == basis_aug[pw_to_aug[ipw]],
            //    so B_pw_owned == B_aug[pw_to_aug[dist_pw.local_rows()]].
            let aug_range = owned_aug_rows_range(n_aug, rank, ranks);
            let local_n_aug = aug_range.len();
            let aug_start = aug_range.start;
            let aug_end = aug_range.end;
            let p_nl = nl_aug.projector_count();
            let max_ao_cols = ao_counts.iter().copied().max().unwrap_or(0);

            // Identify complement rows falling inside aug_range once.
            let mut comp_hits: Vec<(usize, usize)> = Vec::new();
            for (ic, &iaug) in space.comp_to_aug().iter().enumerate() {
                if iaug >= aug_start && iaug < aug_end {
                    comp_hits.push((ic, iaug - aug_start));
                }
            }

            // 1a) Kinetic part of H0_AO,AO: sum_{ic in owned} chi[ic]^† T[ic] chi[ic].
            let comp_range = space.comp_row_range();
            let t_local = agree_mb_result(
                comm,
                (|| -> Result<ComplexMatrix, MixedBasisError> {
                    if !comp_hits.is_empty() {
                        if comp_hits
                            .iter()
                            .any(|&(ic, _)| ic < comp_range.start || ic >= comp_range.end)
                        {
                            return Err(MixedBasisError::Shape(
                                "h0_ao_ao kinetic: comp_hits outside owned comp_row_range".into(),
                            ));
                        }
                        let mut chi_sub = ComplexMatrix::zeros(comp_hits.len(), n_ao)?;
                        let mut t_chi_sub = ComplexMatrix::zeros(comp_hits.len(), n_ao)?;
                        for a in 0..n_ao {
                            let src = space.chi().column(a);
                            let dst_c = chi_sub.column_mut(a);
                            let dst_t = t_chi_sub.column_mut(a);
                            for (r, &(ic, _)) in comp_hits.iter().enumerate() {
                                let iaug = space.comp_to_aug()[ic];
                                let tk = 0.5 * aug_mom[iaug].norm_squared;
                                let v = src[ic - comp_range.start];
                                dst_c[r] = v;
                                dst_t[r] = v * tk;
                            }
                        }
                        Ok(gemm(
                            &chi_sub,
                            MatrixOp::Adjoint,
                            &t_chi_sub,
                            MatrixOp::Identity,
                        )?)
                    } else {
                        Ok(ComplexMatrix::zeros(n_ao, n_ao)?)
                    }
                })(),
                "h0_ao_ao kinetic",
            )?;
            let send_t: Vec<f64> = t_local
                .as_slice()
                .iter()
                .flat_map(|z| [z.re, z.im])
                .collect();
            let mut recv_t = vec![0.0_f64; 2 * n_ao * n_ao];
            comm.tree_sum_f64(&send_t, &mut recv_t)
                .map_err(|e| mpi_err(format!("h0_ao_ao kinetic tree_sum: {e}")))?;
            let h0_t_data: Vec<Complex64> = recv_t
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| Complex64::new(pair[0], pair[1]))
                .collect();
            let mut h0_ao_ao = ComplexMatrix::new(n_ao, n_ao, h0_t_data)?;

            // 1b) Nonlocal part: P_chi = B_aug^† Psi_chi (1/P rows), W_chi = D P_chi,
            //     h0_ao_ao += P_chi^† W_chi, h0_pw_ao_owned = B_pw_owned * W_chi!
            let mut h0_pw_ao_owned = ComplexMatrix::zeros(local_n_pw, n_ao)?;
            if p_nl > 0 {
                let p_chi_local = agree_mb_result(
                    comm,
                    (|| -> Result<ComplexMatrix, MixedBasisError> {
                        if local_n_aug > 0 && !comp_hits.is_empty() {
                            let my_aug_rows: Vec<usize> = aug_range.collect();
                            let beta_aug = ComplexMatrix::new(
                                local_n_aug,
                                p_nl,
                                nl_aug.projector_rows(&my_aug_rows)?,
                            )?;
                            let mut psi_owned = ComplexMatrix::zeros(local_n_aug, n_ao)?;
                            for a in 0..n_ao {
                                let src = space.chi().column(a);
                                let dst = psi_owned.column_mut(a);
                                for &(ic, loc_r) in &comp_hits {
                                    dst[loc_r] = src[ic - comp_range.start];
                                }
                            }
                            Ok(gemm(
                                &beta_aug,
                                MatrixOp::Adjoint,
                                &psi_owned,
                                MatrixOp::Identity,
                            )?)
                        } else {
                            Ok(ComplexMatrix::zeros(p_nl, n_ao)?)
                        }
                    })(),
                    "h0 P_chi",
                )?;
                let send_p: Vec<f64> = p_chi_local
                    .as_slice()
                    .iter()
                    .flat_map(|z| [z.re, z.im])
                    .collect();
                let mut recv_p = vec![0.0_f64; 2 * p_nl * n_ao];
                comm.tree_sum_f64(&send_p, &mut recv_p)
                    .map_err(|e| mpi_err(format!("h0 P_chi tree_sum: {e}")))?;
                let p_chi_vec: Vec<Complex64> = recv_p
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| Complex64::new(pair[0], pair[1]))
                    .collect();
                let mut w_chi_vec = vec![Complex64::default(); p_nl * n_ao];
                nl_aug.couple_projections(&p_chi_vec, &mut w_chi_vec)?;

                let p_chi = ComplexMatrix::new(p_nl, n_ao, p_chi_vec)?;
                let w_chi = ComplexMatrix::new(p_nl, n_ao, w_chi_vec)?;
                let h0_nl_ao = gemm(&p_chi, MatrixOp::Adjoint, &w_chi, MatrixOp::Identity)?;
                for (dst, &v) in h0_ao_ao.as_mut_slice().iter_mut().zip(h0_nl_ao.as_slice()) {
                    *dst += v;
                }
                h0_pw_ao_owned = agree_mb_result(
                    comm,
                    (|| -> Result<ComplexMatrix, MixedBasisError> {
                        if local_n_pw > 0 {
                            let beta_pw = ComplexMatrix::new(
                                local_n_pw,
                                p_nl,
                                nl_pw.projector_rows(dist_pw.local_rows())?,
                            )?;
                            Ok(gemm(
                                &beta_pw,
                                MatrixOp::Identity,
                                &w_chi,
                                MatrixOp::Identity,
                            )?)
                        } else {
                            Ok(ComplexMatrix::zeros(0, n_ao)?)
                        }
                    })(),
                    "h0_pw_ao_owned",
                )?;
            }
            symmetrize_hermitian(&mut h0_ao_ao)?;

            // 2) Build distributed owned-x-plane AoRealSpaceCache when within per-rank 1 GB budget.
            let aug_g_to_fft = grid_aug.g_to_fft();
            let pw_aug_fft_indices: Vec<[usize; 3]> = space
                .pw_to_aug()
                .iter()
                .map(|&iaug| aug_g_to_fft[iaug])
                .collect();
            let comp_aug_fft_indices: Vec<[usize; 3]> = space
                .comp_to_aug()
                .iter()
                .map(|&iaug| aug_g_to_fft[iaug])
                .collect();

            let aug_pw_fft =
                DistributedPairFft::new_direct(aug_dims, &pw_aug_fft_indices, rank, ranks)
                    .map_err(|e| mpi_err(format!("aug_pw_fft: {e}")))?;
            let aug_plane_offsets = plane_offsets_of(&aug_pw_fft);
            let my_plane_points = aug_plane_offsets.len();
            let aug_rows_by_rank = allgather_usize_slices(comm, aug_pw_fft.local_positions())?;

            let is_gamma = space.k_fractional().iter().all(|&k| k.abs() <= 1e-13);
            let bytes_per_elem = if is_gamma {
                std::mem::size_of::<f64>()
            } else {
                std::mem::size_of::<Complex64>()
            };
            let local_est = my_plane_points
                .saturating_mul(n_ao)
                .saturating_mul(bytes_per_elem);
            let max_est = allreduce_max_usize(comm, local_est)?;

            let real_cache = if max_est <= PSI_CHI_REAL_CACHE_BUDGET_BYTES {
                let all_aug_plane_offsets = allgather_usize_slices(comm, &aug_plane_offsets)?;
                let max_plane_points = all_aug_plane_offsets
                    .iter()
                    .map(Vec::len)
                    .max()
                    .unwrap_or(0);

                // Stream Psi_chi(r) ONE column round at a time across ranks so each rank holds
                // only a single 3D FFT scratch pair instead of `local_n_ao` full augmentation grids.
                let (comp_pattern, mut fft, mut rec_arr, mut real_arr) = agree_mb_result(
                    comm,
                    (|| -> Result<_, MixedBasisError> {
                        let comp_pattern =
                            SpherePattern::from_indices(aug_dims, &comp_aug_fft_indices)?;
                        let fft = FftPlan3d::new(aug_dims)?;
                        let rec_arr = Array3::zeros(aug_dims);
                        let real_arr = Array3::zeros(aug_dims);
                        Ok((comp_pattern, fft, rec_arr, real_arr))
                    })(),
                    "psi_chi real-space fft plan",
                )?;

                let complex_est = allreduce_max_usize(
                    comm,
                    my_plane_points
                        .saturating_mul(n_ao)
                        .saturating_mul(std::mem::size_of::<Complex64>()),
                )?;

                let mut is_real = is_gamma;
                let mut built_values: Option<DistAoRealValues> = None;

                if is_gamma {
                    let round_block = max_plane_points;
                    let mut send_round = vec![0.0_f64; ranks * round_block];
                    let mut recv_round = vec![0.0_f64; ranks * round_block];
                    let mut psi = RealMatrix::zeros(my_plane_points, n_ao)?;
                    let mut local_max_im = 0.0_f64;
                    for k in 0..max_ao_cols {
                        let chi_col_opt =
                            space.gather_chi_column_for_round(comm, &ao_disps, &ao_counts, k)?;
                        send_round.fill(0.0);
                        let col_im = agree_mb_result(
                            comm,
                            (|| -> Result<f64, MixedBasisError> {
                                let Some(chi_col) = chi_col_opt.as_ref() else {
                                    return Ok(0.0);
                                };
                                rec_arr.fill(Complex64::default());
                                for (&idx, &val) in comp_aug_fft_indices.iter().zip(chi_col) {
                                    rec_arr[idx] = val;
                                }
                                fft.to_real_pruned(&rec_arr, &comp_pattern, &mut real_arr)?;
                                let sl = real_arr.as_slice().expect("contiguous");
                                let im = sl.iter().map(|z| z.im.abs()).fold(0.0_f64, f64::max);
                                for (q, q_offs) in all_aug_plane_offsets.iter().enumerate() {
                                    let dst = &mut send_round[q * round_block..];
                                    for (i, &gidx) in q_offs.iter().enumerate() {
                                        dst[i] = sl[gidx].re;
                                    }
                                }
                                Ok(im)
                            })(),
                            "psi_chi real-space stream real",
                        )?;
                        local_max_im = local_max_im.max(col_im);
                        if round_block > 0 {
                            comm.alltoall_f64(&send_round, round_block, &mut recv_round)
                                .map_err(|e| mpi_err(format!("psi_chi real transpose: {e}")))?;
                        }
                        for src in 0..ranks {
                            if k < ao_counts[src] && my_plane_points > 0 {
                                let a = ao_disps[src] + k;
                                let dst = &mut psi.as_mut_slice()
                                    [a * my_plane_points..(a + 1) * my_plane_points];
                                dst.copy_from_slice(
                                    &recv_round
                                        [src * round_block..src * round_block + my_plane_points],
                                );
                            }
                        }
                    }
                    // Fail-closed collective realness agreement across all ranks.
                    let mut im_flag = [0.0_f64];
                    comm.tree_sum_f64(&[f64::from(local_max_im >= 1e-12)], &mut im_flag)
                        .map_err(|e| mpi_err(format!("realness agreement: {e}")))?;
                    if im_flag[0] == 0.0 {
                        is_real = true;
                        built_values = Some(DistAoRealValues::Real(psi));
                    } else {
                        is_real = false;
                        drop(psi);
                    }
                }

                if built_values.is_none() && complex_est <= PSI_CHI_REAL_CACHE_BUDGET_BYTES {
                    is_real = false;
                    let round_block = max_plane_points * 2;
                    let mut send_round = vec![0.0_f64; ranks * round_block];
                    let mut recv_round = vec![0.0_f64; ranks * round_block];
                    let mut psi = ComplexMatrix::zeros(my_plane_points, n_ao)?;
                    for k in 0..max_ao_cols {
                        let chi_col_opt =
                            space.gather_chi_column_for_round(comm, &ao_disps, &ao_counts, k)?;
                        send_round.fill(0.0);
                        agree_mb_result(
                            comm,
                            (|| -> Result<(), MixedBasisError> {
                                let Some(chi_col) = chi_col_opt.as_ref() else {
                                    return Ok(());
                                };
                                rec_arr.fill(Complex64::default());
                                for (&idx, &val) in comp_aug_fft_indices.iter().zip(chi_col) {
                                    rec_arr[idx] = val;
                                }
                                fft.to_real_pruned(&rec_arr, &comp_pattern, &mut real_arr)?;
                                let sl = real_arr.as_slice().expect("contiguous");
                                for (q, q_offs) in all_aug_plane_offsets.iter().enumerate() {
                                    let dst = &mut send_round[q * round_block..];
                                    for (i, &gidx) in q_offs.iter().enumerate() {
                                        dst[2 * i] = sl[gidx].re;
                                        dst[2 * i + 1] = sl[gidx].im;
                                    }
                                }
                                Ok(())
                            })(),
                            "psi_chi real-space stream complex",
                        )?;
                        if round_block > 0 {
                            comm.alltoall_f64(&send_round, round_block, &mut recv_round)
                                .map_err(|e| mpi_err(format!("psi_chi complex transpose: {e}")))?;
                        }
                        for src in 0..ranks {
                            if k < ao_counts[src] && my_plane_points > 0 {
                                let a = ao_disps[src] + k;
                                let dst = psi.column_mut(a);
                                let rsrc = &recv_round
                                    [src * round_block..src * round_block + 2 * my_plane_points];
                                for (d, pair) in dst.iter_mut().zip(rsrc.as_chunks::<2>().0) {
                                    *d = Complex64::new(pair[0], pair[1]);
                                }
                            }
                        }
                    }
                    built_values = Some(DistAoRealValues::Complex(psi));
                }

                drop(rec_arr);
                drop(real_arr);

                if let Some(values) = built_values {
                    let remap = AoRemapPlan::new(
                        comm,
                        &pw_rows_by_rank,
                        &aug_rows_by_rank,
                        &pw_aug_fft_indices,
                        aug_dims,
                        is_real,
                    )?;

                    let mut tile_workers = Vec::new();
                    if is_real && my_plane_points > 0 {
                        let max_len = AO_PARSEVAL_TILE.min(my_plane_points);
                        let n_tw = threads
                            .min(my_plane_points.div_ceil(AO_PARSEVAL_TILE))
                            .max(1);
                        let serial_pool = WorkerPool::new(1).map_err(|_| HamiltonianError::Busy)?;
                        for _ in 0..n_tw {
                            tile_workers.push(Mutex::new(AoRealTileScratch {
                                a_tile: RealMatrix::zeros(max_len, n_ao)?,
                                va_tile: RealMatrix::zeros(max_len, n_ao)?,
                                partial: RealMatrix::zeros(n_ao, n_ao)?,
                                ws: RealGemmWorkspace::with_pool(
                                    max_len,
                                    n_ao,
                                    Arc::clone(&serial_pool),
                                )?,
                            }));
                        }
                    }

                    Some(DistributedAoRealCache {
                        aug_pw_fft,
                        aug_plane_offsets,
                        remap,
                        values,
                        tile_workers,
                    })
                } else {
                    None
                }
            } else {
                None
            };

            Some(DistributedAoBlockCache {
                h0_pw_ao_owned,
                h0_ao_ao,
                h_pw_ao_owned: ComplexMatrix::zeros(local_n_pw, n_ao)?,
                h_ao_ao: ComplexMatrix::zeros(n_ao, n_ao)?,
                h_ao_ao_owned: ComplexMatrix::zeros(local_n_ao, n_ao)?,
                real_cache,
                fallback_comp_indices: comp_aug_fft_indices,
                fallback_pw_indices: pw_aug_fft_indices,
            })
        } else {
            None
        };

        Ok(Self {
            space,
            ranks,
            dense_solver_max_dim,
            dist_pw,
            dist_pw_plane_offsets,
            aug_dims,
            smooth_restrict,
            v_epoch: 0,
            v_mean: 0.0,
            ao_counts,
            ao_disps,
            ao_row_start,
            ao_row_end,
            local_rows,
            all_local_rows,
            pw_rows_by_rank,
            pool,
            threads: threads.max(1),
            gemm_ws,
            gemm_rows,
            gemm_cols,
            ao_cache,
            hubbard: None,
        })
    }

    pub fn space(&self) -> &MixedBasisSpace {
        &self.space
    }

    pub fn local_rows(&self) -> &[usize] {
        &self.local_rows
    }

    pub fn global_len(&self) -> usize {
        self.space.n_mixed()
    }

    pub fn uses_dense_solver(&self) -> bool {
        self.space.n_mixed() <= self.dense_solver_max_dim
    }

    /// Attach global on-site Hubbard projector columns $P_{\mathrm{mixed}} = Q^\dagger \tilde{\Phi}_{\mathrm{aug}}$
    /// (`n_mixed × n_hub`), slicing onto this rank's owned rows.
    pub fn set_hubbard_projectors(
        &mut self,
        proj_mixed: &ComplexMatrix,
        site_dims: &[usize],
    ) -> Result<(), MixedBasisError> {
        if proj_mixed.rows() != self.space.n_mixed() {
            return Err(MixedBasisError::Shape(format!(
                "distributed hubbard projector rows {} != n_mixed {}",
                proj_mixed.rows(),
                self.space.n_mixed()
            )));
        }
        let proj_local = self.slice_global_rows(proj_mixed)?;
        self.hubbard = Some(HubbardMixedTerm::new(proj_local, site_dims)?);
        Ok(())
    }

    /// Update the Hubbard coupling blocks $V(n_{\mathrm{in}})$ for `spin`.
    pub fn set_hubbard_coupling(
        &mut self,
        v: &crate::hubbard::Occupations,
        spin: usize,
    ) -> Result<(), MixedBasisError> {
        let Some(hub) = self.hubbard.as_mut() else {
            return Err(MixedBasisError::InvalidConfig(
                "distributed set_hubbard_coupling called without attached hubbard projectors"
                    .into(),
            ));
        };
        hub.set_coupling(v, spin)
    }

    /// Detach any Hubbard term (restoring the bit-identical non-Hubbard path).
    pub fn clear_hubbard(&mut self) {
        self.hubbard = None;
    }

    /// Update the local potential on `aug_dims`, restricting onto the smooth PW grid
    /// and refreshing the distributed AO coupling blocks ($H_{\mathrm{PW,AO}}, H_{\mathrm{AO,AO}}$).
    pub fn set_local_potential<K: Collective>(
        &mut self,
        comm: &K,
        v_aug: &Array3<f64>,
    ) -> Result<(), MixedBasisError> {
        let aug_slice = v_aug
            .as_slice()
            .ok_or_else(|| MixedBasisError::Shape("non-contiguous v_aug".into()))?;
        let n_grid = self.aug_dims[0] * self.aug_dims[1] * self.aug_dims[2];
        if aug_slice.len() != n_grid {
            return Err(MixedBasisError::Shape(format!(
                "v_aug len {} != aug_dims product {n_grid}",
                aug_slice.len()
            )));
        }
        self.v_mean = aug_slice.iter().sum::<f64>() / n_grid as f64;
        self.v_epoch += 1;

        // 1) Update smooth PW potential on owned smooth x-planes.
        if let Some(sr) = &mut self.smooth_restrict {
            for (dst, &v) in sr.dense_real_c.iter_mut().zip(aug_slice) {
                *dst = Complex64::new(v, 0.0);
            }
            sr.fft_aug
                .to_reciprocal(&sr.dense_real_c, &mut sr.dense_rec)?;
            let dense_slice = sr
                .dense_rec
                .as_slice()
                .ok_or_else(|| MixedBasisError::Shape("non-contiguous dense_rec".into()))?;
            let smooth_slice = sr
                .smooth_rec
                .as_slice_mut()
                .ok_or_else(|| MixedBasisError::Shape("non-contiguous smooth_rec".into()))?;
            sr.transfer.restrict(dense_slice, smooth_slice)?;
            sr.fft_smooth
                .to_real(&sr.smooth_rec, &mut sr.smooth_real_c)?;
            let sm_real = sr
                .smooth_real_c
                .as_slice()
                .ok_or_else(|| MixedBasisError::Shape("non-contiguous smooth_real_c".into()))?;
            let v_smooth_owned: Vec<f64> = self
                .dist_pw_plane_offsets
                .iter()
                .map(|&idx| sm_real[idx].re)
                .collect();
            self.dist_pw
                .set_owned_potential(&v_smooth_owned, self.v_epoch)?;
        } else {
            let v_owned: Vec<f64> = self
                .dist_pw_plane_offsets
                .iter()
                .map(|&idx| aug_slice[idx])
                .collect();
            self.dist_pw.set_owned_potential(&v_owned, self.v_epoch)?;
        }

        // 2) Refresh distributed H_AO,AO and owned rows of H_PW,AO.
        let Some(cache) = &mut self.ao_cache else {
            return Ok(());
        };
        let n_ao = self.space.n_ao_kept();
        let inv_n = 1.0 / n_grid as f64;
        let local_n_ao = self.ao_row_end - self.ao_row_start;

        if let Some(rc) = &mut cache.real_cache {
            let my_pts = rc.aug_plane_offsets.len();
            let v_owned: Vec<f64> = rc
                .aug_plane_offsets
                .iter()
                .map(|&idx| aug_slice[idx])
                .collect();

            match &rc.values {
                DistAoRealValues::Real(psi) => {
                    // 2a) H_AO,AO: L2-tiled real dgemm on owned planes + single tiny tree_sum_f64.
                    let mut local_acc = vec![0.0_f64; n_ao * n_ao];
                    if my_pts > 0 {
                        let psi_slice = psi.as_slice();
                        let n_tiles = my_pts.div_ceil(AO_PARSEVAL_TILE);
                        let n_tw = rc.tile_workers.len().max(1);
                        let parts = parallel_chunk_collect(
                            Some(&self.pool),
                            n_tw,
                            n_tiles,
                            |w_idx, t_start, t_end| {
                                let mut acc = vec![0.0_f64; n_ao * n_ao];
                                if t_start >= t_end {
                                    return Ok(acc);
                                }
                                let mut guard = rc.tile_workers[w_idx].lock().expect("lock");
                                let tile = &mut *guard;
                                for t in t_start..t_end {
                                    let r0 = t * AO_PARSEVAL_TILE;
                                    let r1 = (r0 + AO_PARSEVAL_TILE).min(my_pts);
                                    let len = r1 - r0;
                                    tile.a_tile.reshape_within_storage(len, n_ao)?;
                                    tile.va_tile.reshape_within_storage(len, n_ao)?;
                                    for col in 0..n_ao {
                                        let src = &psi_slice[col * my_pts + r0..col * my_pts + r1];
                                        let dst_a = &mut tile.a_tile.as_mut_slice()
                                            [col * len..(col + 1) * len];
                                        let dst_va = &mut tile.va_tile.as_mut_slice()
                                            [col * len..(col + 1) * len];
                                        dst_a.copy_from_slice(src);
                                        for i in 0..len {
                                            dst_va[i] = src[i] * v_owned[r0 + i];
                                        }
                                    }
                                    tile.ws.multiply_into(
                                        tile.a_tile.as_ref(),
                                        RealOp::Transpose,
                                        tile.va_tile.as_ref(),
                                        tile.partial.as_mut(),
                                    )?;
                                    for (d, &p) in acc.iter_mut().zip(tile.partial.as_slice()) {
                                        *d += p;
                                    }
                                }
                                Ok(acc)
                            },
                        )?;
                        for part in parts {
                            for (d, &p) in local_acc.iter_mut().zip(&part) {
                                *d += p;
                            }
                        }
                    }
                    let mut global_acc = vec![0.0_f64; n_ao * n_ao];
                    comm.tree_sum_f64(&local_acc, &mut global_acc)
                        .map_err(|e| mpi_err(format!("H_AO,AO real tree_sum: {e}")))?;
                    for (dst, (&vr, &h0)) in cache
                        .h_ao_ao
                        .as_mut_slice()
                        .iter_mut()
                        .zip(global_acc.iter().zip(cache.h0_ao_ao.as_slice()))
                    {
                        *dst = Complex64::new(vr * inv_n, 0.0) + h0;
                    }
                    symmetrize_hermitian(&mut cache.h_ao_ao)?;

                    // 2b) H_PW,AO: DistributedPairFft pruned forward FFTs on owned x-planes
                    //     with exact 2-column real-pair packing when inversion-symmetric.
                    let psi_slice = psi.as_slice();
                    let plane_count = rc.aug_pw_fft.plane_count();
                    let plane_len = rc.aug_pw_fft.rows() * self.aug_dims[2];
                    let aug_ll = rc.aug_pw_fft.local_len();

                    if rc.remap.has_neg() {
                        let n_pairs = n_ao.div_ceil(2);
                        for pair_base in (0..n_pairs).step_by(DIST_AO_FFT_BATCH) {
                            let batch_np = (n_pairs - pair_base).min(DIST_AO_FFT_BATCH);
                            rc.aug_pw_fft.prepare_forward_batch(batch_np);
                            for t in 0..batch_np {
                                let a0 = 2 * (pair_base + t);
                                let a1 = a0 + 1;
                                let c0 = &psi_slice[a0 * my_pts..(a0 + 1) * my_pts];
                                let c1 =
                                    (a1 < n_ao).then(|| &psi_slice[a1 * my_pts..(a1 + 1) * my_pts]);
                                for pi in 0..plane_count {
                                    let p0 = pi * plane_len;
                                    let dst = rc.aug_pw_fft.plane_mut();
                                    if let Some(c1_sl) = c1 {
                                        for (k, d) in dst.iter_mut().enumerate().take(plane_len) {
                                            let r = p0 + k;
                                            let vr = v_owned[r];
                                            *d = Complex64::new(vr * c0[r], vr * c1_sl[r]);
                                        }
                                    } else {
                                        for (k, d) in dst.iter_mut().enumerate().take(plane_len) {
                                            let r = p0 + k;
                                            *d = Complex64::new(v_owned[r] * c0[r], 0.0);
                                        }
                                    }
                                    rc.aug_pw_fft
                                        .to_reciprocal_plane_in(t, batch_np, pi)
                                        .map_err(|e| {
                                            mpi_err(format!("to_reciprocal_plane: {e}"))
                                        })?;
                                }
                            }
                            let mut rec_batch = vec![Complex64::default(); aug_ll * batch_np];
                            rc.aug_pw_fft
                                .finish_to_reciprocal_batch(comm, &mut rec_batch, batch_np)
                                .map_err(|e| mpi_err(format!("finish_to_reciprocal: {e}")))?;
                            rc.remap.unpack_real_pairs(
                                comm,
                                &rec_batch,
                                batch_np,
                                2 * pair_base,
                                n_ao,
                                &cache.h0_pw_ao_owned,
                                &mut cache.h_pw_ao_owned,
                            )?;
                        }
                    } else {
                        for a_base in (0..n_ao).step_by(DIST_AO_FFT_BATCH) {
                            let batch_np = (n_ao - a_base).min(DIST_AO_FFT_BATCH);
                            rc.aug_pw_fft.prepare_forward_batch(batch_np);
                            for t in 0..batch_np {
                                let a = a_base + t;
                                let c = &psi_slice[a * my_pts..(a + 1) * my_pts];
                                for pi in 0..plane_count {
                                    let p0 = pi * plane_len;
                                    let dst = rc.aug_pw_fft.plane_mut();
                                    for (k, d) in dst.iter_mut().enumerate().take(plane_len) {
                                        let r = p0 + k;
                                        *d = Complex64::new(v_owned[r] * c[r], 0.0);
                                    }
                                    rc.aug_pw_fft
                                        .to_reciprocal_plane_in(t, batch_np, pi)
                                        .map_err(|e| {
                                            mpi_err(format!("to_reciprocal_plane: {e}"))
                                        })?;
                                }
                            }
                            let mut rec_batch = vec![Complex64::default(); aug_ll * batch_np];
                            rc.aug_pw_fft
                                .finish_to_reciprocal_batch(comm, &mut rec_batch, batch_np)
                                .map_err(|e| mpi_err(format!("finish_to_reciprocal: {e}")))?;
                            rc.remap.unpack_complex(
                                comm,
                                &rec_batch,
                                batch_np,
                                a_base,
                                &cache.h0_pw_ao_owned,
                                &mut cache.h_pw_ao_owned,
                            )?;
                        }
                    }
                }
                DistAoRealValues::Complex(psi) => {
                    // 2a) H_AO,AO: L2-tiled zgemm on owned planes + single tiny tree_sum_f64.
                    let mut local_acc = vec![Complex64::default(); n_ao * n_ao];
                    if my_pts > 0 {
                        let tile_len = 4096usize.min(my_pts);
                        let n_tiles = my_pts.div_ceil(tile_len);
                        let mut full_a = ComplexMatrix::zeros(tile_len, n_ao)?;
                        let mut full_va = ComplexMatrix::zeros(tile_len, n_ao)?;
                        for t in 0..n_tiles {
                            let r0 = t * tile_len;
                            let r1 = (r0 + tile_len).min(my_pts);
                            let len = r1 - r0;
                            let partial = if len == tile_len {
                                for col in 0..n_ao {
                                    let src = &psi.column(col)[r0..r1];
                                    full_a.column_mut(col).copy_from_slice(src);
                                    let dst = full_va.column_mut(col);
                                    for i in 0..len {
                                        dst[i] = src[i] * v_owned[r0 + i];
                                    }
                                }
                                gemm(&full_a, MatrixOp::Adjoint, &full_va, MatrixOp::Identity)?
                            } else {
                                let mut a_t = ComplexMatrix::zeros(len, n_ao)?;
                                let mut va_t = ComplexMatrix::zeros(len, n_ao)?;
                                for col in 0..n_ao {
                                    let src = &psi.column(col)[r0..r1];
                                    a_t.column_mut(col).copy_from_slice(src);
                                    let dst = va_t.column_mut(col);
                                    for i in 0..len {
                                        dst[i] = src[i] * v_owned[r0 + i];
                                    }
                                }
                                gemm(&a_t, MatrixOp::Adjoint, &va_t, MatrixOp::Identity)?
                            };
                            for (d, &p) in local_acc.iter_mut().zip(partial.as_slice()) {
                                *d += p;
                            }
                        }
                    }
                    let send_f: Vec<f64> = local_acc.iter().flat_map(|z| [z.re, z.im]).collect();
                    let mut recv_f = vec![0.0_f64; 2 * n_ao * n_ao];
                    comm.tree_sum_f64(&send_f, &mut recv_f)
                        .map_err(|e| mpi_err(format!("H_AO,AO complex tree_sum: {e}")))?;
                    for (dst, (pair, &h0)) in cache.h_ao_ao.as_mut_slice().iter_mut().zip(
                        recv_f
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .zip(cache.h0_ao_ao.as_slice()),
                    ) {
                        *dst = Complex64::new(pair[0], pair[1]) * inv_n + h0;
                    }
                    symmetrize_hermitian(&mut cache.h_ao_ao)?;

                    // 2b) H_PW,AO: DistributedPairFft pruned forward FFTs on owned x-planes.
                    let plane_count = rc.aug_pw_fft.plane_count();
                    let plane_len = rc.aug_pw_fft.rows() * self.aug_dims[2];
                    let aug_ll = rc.aug_pw_fft.local_len();
                    for a_base in (0..n_ao).step_by(DIST_AO_FFT_BATCH) {
                        let batch_np = (n_ao - a_base).min(DIST_AO_FFT_BATCH);
                        rc.aug_pw_fft.prepare_forward_batch(batch_np);
                        for t in 0..batch_np {
                            let a = a_base + t;
                            let c = psi.column(a);
                            for pi in 0..plane_count {
                                let p0 = pi * plane_len;
                                let dst = rc.aug_pw_fft.plane_mut();
                                for (k, d) in dst.iter_mut().enumerate().take(plane_len) {
                                    let r = p0 + k;
                                    *d = c[r] * v_owned[r];
                                }
                                rc.aug_pw_fft
                                    .to_reciprocal_plane_in(t, batch_np, pi)
                                    .map_err(|e| mpi_err(format!("to_reciprocal_plane: {e}")))?;
                            }
                        }
                        let mut rec_batch = vec![Complex64::default(); aug_ll * batch_np];
                        rc.aug_pw_fft
                            .finish_to_reciprocal_batch(comm, &mut rec_batch, batch_np)
                            .map_err(|e| mpi_err(format!("finish_to_reciprocal: {e}")))?;
                        rc.remap.unpack_complex(
                            comm,
                            &rec_batch,
                            batch_np,
                            a_base,
                            &cache.h0_pw_ao_owned,
                            &mut cache.h_pw_ao_owned,
                        )?;
                    }
                }
            }
        } else {
            // > 1 GB/rank fallback: each rank transforms only its ao_row_start..ao_row_end columns
            // via pruned local FFTs and redistributes via allgatherv / alltoall.
            let n_pw = self.space.n_pw();
            let n_comp = self.space.n_comp();
            let max_ao_cols = self.ao_counts.iter().copied().max().unwrap_or(0);
            let mut v_pw_mine = ComplexMatrix::zeros(n_pw, local_n_ao)?;
            let mut v_comp_mine = ComplexMatrix::zeros(n_comp, local_n_ao)?;
            let comp_pat =
                SpherePattern::from_indices(self.aug_dims, &cache.fallback_comp_indices)?;
            let mut fft = FftPlan3d::new(self.aug_dims)?;
            let mut rec_arr = Array3::zeros(self.aug_dims);
            let mut real_arr = Array3::zeros(self.aug_dims);
            for k in 0..max_ao_cols {
                let chi_col_opt = self.space.gather_chi_column_for_round(
                    comm,
                    &self.ao_disps,
                    &self.ao_counts,
                    k,
                )?;
                if let Some(chi_col) = chi_col_opt {
                    rec_arr.fill(Complex64::default());
                    for (&idx, &val) in cache.fallback_comp_indices.iter().zip(&chi_col) {
                        rec_arr[idx] = val;
                    }
                    fft.to_real_pruned(&rec_arr, &comp_pat, &mut real_arr)?;
                    for (z, &v) in real_arr.iter_mut().zip(aug_slice) {
                        *z *= v;
                    }
                    fft.to_reciprocal(&real_arr, &mut rec_arr)?;
                    let dst_pw = v_pw_mine.column_mut(k);
                    for (ipw, &idx) in cache.fallback_pw_indices.iter().enumerate() {
                        dst_pw[ipw] = rec_arr[idx];
                    }
                    let dst_comp = v_comp_mine.column_mut(k);
                    for (ic, &idx) in cache.fallback_comp_indices.iter().enumerate() {
                        dst_comp[ic] = rec_arr[idx];
                    }
                }
            }
            // Assemble H_AO,AO from local columns.
            if self.space.is_comp_distributed() {
                let rank_comp_counts = self.space.comp_rank_counts().ok_or_else(|| {
                    MixedBasisError::Shape("fallback missing comp_rank_counts".into())
                })?;
                let comp_disps = dft_mpi::block_displacements(rank_comp_counts);
                let local_c = self.space.comp_row_range().len();
                let max_c = rank_comp_counts.iter().copied().max().unwrap_or(0);
                let cblk = 2 * max_c * max_ao_cols;
                let mut v_comp_owned = ComplexMatrix::zeros(local_c, n_ao)?;
                if cblk > 0 {
                    let mut send_c = vec![0.0_f64; self.ranks * cblk];
                    for q in 0..self.ranks {
                        let c_q = rank_comp_counts[q];
                        let c_d = comp_disps[q];
                        if c_q == 0 {
                            continue;
                        }
                        let base = q * cblk;
                        for loc_a in 0..local_n_ao {
                            let col = v_comp_mine.column(loc_a);
                            let dst =
                                &mut send_c[base + 2 * loc_a * c_q..base + 2 * (loc_a + 1) * c_q];
                            for (i, z) in col[c_d..c_d + c_q].iter().enumerate() {
                                dst[2 * i] = z.re;
                                dst[2 * i + 1] = z.im;
                            }
                        }
                    }
                    let mut recv_c = vec![0.0_f64; self.ranks * cblk];
                    comm.alltoall_f64(&send_c, cblk, &mut recv_c)
                        .map_err(|e| mpi_err(format!("fallback v_comp alltoall: {e}")))?;
                    if local_c > 0 {
                        for src in 0..self.ranks {
                            let a_src = self.ao_counts[src];
                            let a_d = self.ao_disps[src];
                            let base = src * cblk;
                            for loc_a in 0..a_src {
                                let dst = v_comp_owned.column_mut(a_d + loc_a);
                                let slice = &recv_c
                                    [base + 2 * loc_a * local_c..base + 2 * (loc_a + 1) * local_c];
                                for (d, pair) in dst.iter_mut().zip(slice.as_chunks::<2>().0) {
                                    *d = Complex64::new(pair[0], pair[1]);
                                }
                            }
                        }
                    }
                }
                let v_ao_partial = if local_c > 0 {
                    gemm(
                        self.space.chi(),
                        MatrixOp::Adjoint,
                        &v_comp_owned,
                        MatrixOp::Identity,
                    )?
                } else {
                    ComplexMatrix::zeros(n_ao, n_ao)?
                };
                let send_ao_f: Vec<f64> = v_ao_partial
                    .as_slice()
                    .iter()
                    .flat_map(|z| [z.re, z.im])
                    .collect();
                let mut all_ao_f = vec![0.0_f64; 2 * n_ao * n_ao];
                comm.tree_sum_f64(&send_ao_f, &mut all_ao_f)
                    .map_err(|e| mpi_err(format!("fallback H_AO,AO tree_sum: {e}")))?;
                for (dst, (pair, &h0)) in cache.h_ao_ao.as_mut_slice().iter_mut().zip(
                    all_ao_f
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .zip(cache.h0_ao_ao.as_slice()),
                ) {
                    *dst = Complex64::new(pair[0], pair[1]) + h0;
                }
            } else {
                let v_ao_mine = if local_n_ao > 0 {
                    gemm(
                        self.space.chi(),
                        MatrixOp::Adjoint,
                        &v_comp_mine,
                        MatrixOp::Identity,
                    )?
                } else {
                    ComplexMatrix::zeros(n_ao, 0)?
                };
                let send_ao_f: Vec<f64> = v_ao_mine
                    .as_slice()
                    .iter()
                    .flat_map(|z| [z.re, z.im])
                    .collect();
                let recv_ao_counts: Vec<usize> =
                    self.ao_counts.iter().map(|&c| 2 * n_ao * c).collect();
                let mut all_ao_f = vec![0.0_f64; 2 * n_ao * n_ao];
                comm.allgatherv_f64(&send_ao_f, &recv_ao_counts, &mut all_ao_f)
                    .map_err(|e| mpi_err(format!("fallback H_AO,AO gather: {e}")))?;
                for (dst, (pair, &h0)) in cache.h_ao_ao.as_mut_slice().iter_mut().zip(
                    all_ao_f
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .zip(cache.h0_ao_ao.as_slice()),
                ) {
                    *dst = Complex64::new(pair[0], pair[1]) + h0;
                }
            }
            symmetrize_hermitian(&mut cache.h_ao_ao)?;

            // Redistribute v_pw_mine into h_pw_ao_owned.
            let max_pw_rows = self.pw_rows_by_rank.iter().map(Vec::len).max().unwrap_or(0);
            let max_ao_cols = self.ao_counts.iter().copied().max().unwrap_or(0);
            let blk = max_pw_rows * max_ao_cols * 2;
            if blk > 0 {
                let mut send_b = vec![0.0_f64; self.ranks * blk];
                for (q, q_rows) in self.pw_rows_by_rank.iter().enumerate() {
                    let base = q * blk;
                    for loc_a in 0..local_n_ao {
                        let col = v_pw_mine.column(loc_a);
                        for (dst_r, &ipw) in q_rows.iter().enumerate() {
                            let off = base + (loc_a * max_pw_rows + dst_r) * 2;
                            send_b[off] = col[ipw].re;
                            send_b[off + 1] = col[ipw].im;
                        }
                    }
                }
                let mut recv_b = vec![0.0_f64; self.ranks * blk];
                comm.alltoall_f64(&send_b, blk, &mut recv_b)
                    .map_err(|e| mpi_err(format!("fallback H_PW,AO alltoall: {e}")))?;
                for src in 0..self.ranks {
                    let base = src * blk;
                    let c_src = self.ao_counts[src];
                    let a_base = self.ao_disps[src];
                    for loc_a in 0..c_src {
                        let a = a_base + loc_a;
                        for dst_r in 0..self.dist_pw.local_rows().len() {
                            let off = base + (loc_a * max_pw_rows + dst_r) * 2;
                            let v = Complex64::new(recv_b[off], recv_b[off + 1]);
                            cache.h_pw_ao_owned[(dst_r, a)] = v + cache.h0_pw_ao_owned[(dst_r, a)];
                        }
                    }
                }
            }
        }

        // Cache this rank's owned rows of H_AO,AO (local_n_ao × n_ao).
        for a_col in 0..n_ao {
            for (loc_r, a_row) in (self.ao_row_start..self.ao_row_end).enumerate() {
                cache.h_ao_ao_owned[(loc_r, a_col)] = cache.h_ao_ao[(a_row, a_col)];
            }
        }

        Ok(())
    }

    /// Exact diagonal preconditioner on this rank's `local_rows`.
    pub fn diagonal_preconditioner(&self) -> Vec<f64> {
        let local_n_pw = self.dist_pw.local_rows().len();
        let local_n_ao = self.ao_row_end - self.ao_row_start;
        let mut diag = Vec::with_capacity(local_n_pw + local_n_ao);
        for &d in self.dist_pw.diagonal_static() {
            diag.push(d + self.v_mean);
        }
        if let Some(cache) = &self.ao_cache {
            for a in self.ao_row_start..self.ao_row_end {
                diag.push(cache.h_ao_ao[(a, a)].re);
            }
        }
        if let Some(hub) = &self.hubbard {
            hub.add_diagonal(&mut diag);
        }
        diag
    }

    /// Slice a global `n_mixed × m` matrix onto this rank's owned rows (`local_rows.len() × m`).
    pub fn slice_global_rows(
        &self,
        global: &ComplexMatrix,
    ) -> Result<ComplexMatrix, MixedBasisError> {
        let m = global.cols();
        let local_len = self.local_rows.len();
        let mut out = ComplexMatrix::zeros(local_len, m)?;
        for col in 0..m {
            let src = global.column(col);
            let dst = out.column_mut(col);
            for (loc_r, &g_r) in self.local_rows.iter().enumerate() {
                dst[loc_r] = src[g_r];
            }
        }
        Ok(out)
    }

    /// Gather a distributed `local_rows.len() × m` block into a replicated global `n_mixed × m` matrix.
    pub fn gather_global_rows<K: Collective>(
        &self,
        comm: &K,
        local: &ComplexMatrix,
    ) -> Result<ComplexMatrix, MixedBasisError> {
        let n_mixed = self.space.n_mixed();
        let m = local.cols();
        if local.rows() != self.local_rows.len() {
            return Err(MixedBasisError::Shape(format!(
                "gather_global_rows: local.rows() {} != {}",
                local.rows(),
                self.local_rows.len()
            )));
        }
        let send_f: Vec<f64> = local.as_slice().iter().flat_map(|z| [z.re, z.im]).collect();
        let counts: Vec<usize> = self
            .all_local_rows
            .iter()
            .map(|rows| 2 * rows.len() * m)
            .collect();
        let mut recv_f = vec![0.0_f64; counts.iter().sum()];
        comm.allgatherv_f64(&send_f, &counts, &mut recv_f)
            .map_err(|e| mpi_err(format!("gather_global_rows: {e}")))?;

        let mut global = ComplexMatrix::zeros(n_mixed, m)?;
        let mut off = 0usize;
        for rows in &self.all_local_rows {
            let rlen = rows.len();
            for col in 0..m {
                let dst = global.column_mut(col);
                for (loc_r, &g_r) in rows.iter().enumerate() {
                    let k = off + (col * rlen + loc_r) * 2;
                    dst[g_r] = Complex64::new(recv_f[k], recv_f[k + 1]);
                }
            }
            off += 2 * rlen * m;
        }
        Ok(global)
    }

    /// Distributed Rayleigh–Ritz starting diagonalization on an orthonormal global starting basis.
    /// Returns distributed `(u0_local, hu0_local, m)` for zero-extra-cost `initial_hx` handoff.
    pub fn rayleigh_ritz_start<K: Collective>(
        &mut self,
        comm: &K,
        global_basis: &ComplexMatrix,
        nbands: usize,
    ) -> Result<(ComplexMatrix, ComplexMatrix, usize), MixedBasisError> {
        let n = self.space.n_mixed();
        let m = global_basis.cols();
        if global_basis.rows() != n || nbands == 0 || nbands > m {
            return Err(MixedBasisError::Shape(format!(
                "distributed rayleigh_ritz_start invalid shape: {}x{}, nbands={nbands}, n_mixed={n}",
                global_basis.rows(),
                m
            )));
        }
        let basis_local = self.slice_global_rows(global_basis)?;
        let mut h_local = ComplexMatrix::zeros(basis_local.rows(), m)?;
        self.apply_block(comm, &basis_local, &mut h_local)?;

        // Local Gram contribution basis_local^† * h_local -> tree_sum_f64 (tiny m × m).
        let h_sub_local = if basis_local.rows() > 0 {
            gemm(
                &basis_local,
                MatrixOp::Adjoint,
                &h_local,
                MatrixOp::Identity,
            )?
        } else {
            ComplexMatrix::zeros(m, m)?
        };
        let send_f: Vec<f64> = h_sub_local
            .as_slice()
            .iter()
            .flat_map(|z| [z.re, z.im])
            .collect();
        let mut recv_f = vec![0.0_f64; 2 * m * m];
        comm.tree_sum_f64(&send_f, &mut recv_f)
            .map_err(|e| mpi_err(format!("rayleigh_ritz tree_sum: {e}")))?;
        let data: Vec<Complex64> = recv_f
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| Complex64::new(p[0], p[1]))
            .collect();
        let mut h_sub = ComplexMatrix::new(m, m, data)?;
        symmetrize_hermitian(&mut h_sub)?;
        let (_evals, evecs) = hermitian_eigh(&h_sub)?;

        let mut y_nb = ComplexMatrix::zeros(m, nbands)?;
        for b in 0..nbands {
            y_nb.column_mut(b).copy_from_slice(evecs.column(b));
        }
        let (u0_local, hu0_local) = if basis_local.rows() > 0 {
            (
                gemm(&basis_local, MatrixOp::Identity, &y_nb, MatrixOp::Identity)?,
                gemm(&h_local, MatrixOp::Identity, &y_nb, MatrixOp::Identity)?,
            )
        } else {
            (
                ComplexMatrix::zeros(0, nbands)?,
                ComplexMatrix::zeros(0, nbands)?,
            )
        };
        Ok((u0_local, hu0_local, m))
    }

    /// Solve for the lowest `options.bands` eigenpairs using BAANDI's MPI-distributed
    /// `ref_davidson_complex::solve_with_initial_hx` (or exact dense eigensolve when
    /// `n_mixed <= dense_solver_max_dim`).
    pub fn solve_reference_davidson<K: Collective>(
        &mut self,
        comm: &K,
        start_local: &ComplexMatrix,
        initial_hx_local: Option<&ComplexMatrix>,
        mut options: RefDavidsonOptions,
    ) -> Result<DistributedMixedBasisEigenSolve, MixedBasisError> {
        let n = self.space.n_mixed();
        let nbands = options.bands;
        if nbands == 0 || nbands > n {
            return Err(MixedBasisError::Shape(format!(
                "distributed solve_reference_davidson requested {nbands} bands for dim {n}"
            )));
        }

        if n <= self.dense_solver_max_dim {
            let (h_mat, mut h_columns) = self.assemble_dense_hamiltonian_counted(comm)?;
            let (mut evals, evecs) = hermitian_eigh(&h_mat)?;
            evals.truncate(nbands);
            let mut u_global = ComplexMatrix::zeros(n, nbands)?;
            for b in 0..nbands {
                u_global.column_mut(b).copy_from_slice(evecs.column(b));
            }
            let u_local = self.slice_global_rows(&u_global)?;
            let mut hu_local = ComplexMatrix::zeros(u_local.rows(), nbands)?;
            self.apply_block(comm, &u_local, &mut hu_local)?;
            h_columns += nbands;
            let residuals = distributed_residual_norms(comm, &u_local, &hu_local, &evals)?;
            return Ok(DistributedMixedBasisEigenSolve {
                eigenvalues: evals,
                eigenvectors_local: u_local,
                hx_local: hu_local,
                residuals,
                converged: vec![true; nbands],
                iterations: 1,
                h_columns,
                restarts: 0,
            });
        }

        options.return_hx = true;
        let diag = self.diagonal_preconditioner();
        let sol = ref_davidson_complex::solve_with_initial_hx(
            comm,
            self,
            start_local,
            &diag,
            options,
            initial_hx_local,
        )?;
        let hx_local = sol.hx.ok_or_else(|| {
            MixedBasisError::Shape("ref_davidson_complex did not return hx".into())
        })?;
        let residuals =
            distributed_residual_norms(comm, &sol.eigenvectors, &hx_local, &sol.eigenvalues)?;
        let iterations = sol.record.iterations.len().max(1);
        let h_columns = sol.record.h_columns;
        let restarts = sol.record.restarts;
        Ok(DistributedMixedBasisEigenSolve {
            eigenvalues: sol.eigenvalues,
            eigenvectors_local: sol.eigenvectors,
            hx_local,
            residuals,
            converged: sol.converged,
            iterations,
            h_columns,
            restarts,
        })
    }

    /// Distributed exact-residual Davidson polish for strict residual certification
    /// (`||H u_b - eps_b u_b||_2 <= res_tol` for all `b < req_bands`), used when
    /// Ritz-change Davidson already hit machine precision in `|dE|` while a strict
    /// residual-norm bound is still requested.
    #[allow(clippy::too_many_arguments)]
    pub fn polish_residuals<K: Collective>(
        &mut self,
        comm: &K,
        start_local: &ComplexMatrix,
        initial_hx_local: &ComplexMatrix,
        initial_evals: &[f64],
        req_bands: usize,
        res_tol: f64,
        max_iter: usize,
    ) -> Result<DistributedMixedBasisEigenSolve, MixedBasisError> {
        let n = self.space.n_mixed();
        let nbands = start_local.cols();
        let local_len = self.local_rows.len();
        let req = req_bands.clamp(1, nbands);
        let max_sub = (4 * nbands).min(n).max(nbands);
        let diag = self.diagonal_preconditioner();

        let mut cur_u = start_local.clone();
        let mut cur_hx = initial_hx_local.clone();
        let mut cur_evals = initial_evals.to_vec();
        let mut v_cols: Vec<Vec<Complex64>> =
            (0..nbands).map(|b| cur_u.column(b).to_vec()).collect();
        let mut hv_cols: Vec<Vec<Complex64>> =
            (0..nbands).map(|b| cur_hx.column(b).to_vec()).collect();

        let mut iterations = 0usize;
        let mut h_columns = 0usize;
        let mut restarts = 0usize;
        let mut residuals = distributed_residual_norms(comm, &cur_u, &cur_hx, &cur_evals)?;

        for _ in 0..max_iter.max(1) {
            let active: Vec<usize> = (0..req).filter(|&b| residuals[b] > res_tol).collect();
            if active.is_empty() {
                break;
            }
            iterations += 1;

            if v_cols.len() + active.len() > max_sub {
                v_cols = (0..nbands).map(|b| cur_u.column(b).to_vec()).collect();
                hv_cols = (0..nbands).map(|b| cur_hx.column(b).to_vec()).collect();
                restarts += 1;
            }

            // Build preconditioned residual corrections on owned rows.
            let mut t_cols: Vec<Vec<Complex64>> = Vec::with_capacity(active.len());
            for &b in &active {
                let eps = cur_evals[b];
                let u = cur_u.column(b);
                let hu = cur_hx.column(b);
                let mut col = Vec::with_capacity(local_len);
                for i in 0..local_len {
                    let r = hu[i] - eps * u[i];
                    let d = diag[i] - eps;
                    let denom = if d.abs() < 0.1 {
                        0.1_f64.copysign(d)
                    } else {
                        d
                    };
                    col.push(r / denom);
                }
                t_cols.push(col);
            }

            // Two-pass distributed classical Gram-Schmidt against existing subspace V.
            let v_dim = v_cols.len();
            let k_raw = t_cols.len();
            let mut v_mat = ComplexMatrix::zeros(local_len, v_dim)?;
            for (j, col) in v_cols.iter().enumerate() {
                v_mat.column_mut(j).copy_from_slice(col);
            }
            let mut t_mat = ComplexMatrix::zeros(local_len, k_raw)?;
            for (j, col) in t_cols.iter().enumerate() {
                t_mat.column_mut(j).copy_from_slice(col);
            }
            for _ in 0..2 {
                let ov_local = if local_len > 0 {
                    gemm(&v_mat, MatrixOp::Adjoint, &t_mat, MatrixOp::Identity)?
                } else {
                    ComplexMatrix::zeros(v_dim, k_raw)?
                };
                let send_f: Vec<f64> = ov_local
                    .as_slice()
                    .iter()
                    .flat_map(|z| [z.re, z.im])
                    .collect();
                let mut recv_f = vec![0.0_f64; 2 * v_dim * k_raw];
                comm.tree_sum_f64(&send_f, &mut recv_f)
                    .map_err(|e| mpi_err(format!("polish_residuals ov tree_sum: {e}")))?;
                let ov_data: Vec<Complex64> = recv_f
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|p| Complex64::new(p[0], p[1]))
                    .collect();
                let ov = ComplexMatrix::new(v_dim, k_raw, ov_data)?;
                if local_len > 0 {
                    let proj = gemm(&v_mat, MatrixOp::Identity, &ov, MatrixOp::Identity)?;
                    for (dst, &p) in t_mat.as_mut_slice().iter_mut().zip(proj.as_slice()) {
                        *dst -= p;
                    }
                }
            }

            // Orthonormalize surviving correction columns sequentially via distributed MGS.
            let mut new_cols: Vec<Vec<Complex64>> = Vec::with_capacity(k_raw);
            for j in 0..k_raw {
                let mut cand = t_mat.column(j).to_vec();
                for _ in 0..2 {
                    if !new_cols.is_empty() {
                        let mut dots_local = vec![0.0_f64; 2 * new_cols.len()];
                        for (q, prev) in new_cols.iter().enumerate() {
                            let mut acc = Complex64::default();
                            for (&p, &c) in prev.iter().zip(&cand) {
                                acc += p.conj() * c;
                            }
                            dots_local[2 * q] = acc.re;
                            dots_local[2 * q + 1] = acc.im;
                        }
                        let mut dots = vec![0.0_f64; 2 * new_cols.len()];
                        comm.tree_sum_f64(&dots_local, &mut dots)
                            .map_err(|e| mpi_err(format!("polish_residuals mgs tree_sum: {e}")))?;
                        for (q, prev) in new_cols.iter().enumerate() {
                            let alpha = Complex64::new(dots[2 * q], dots[2 * q + 1]);
                            for (c, &p) in cand.iter_mut().zip(prev) {
                                *c -= alpha * p;
                            }
                        }
                    }
                }
                let local_n2: f64 = cand.iter().map(Complex64::norm_sqr).sum();
                let mut global_n2 = [0.0_f64];
                comm.tree_sum_f64(&[local_n2], &mut global_n2)
                    .map_err(|e| mpi_err(format!("polish_residuals norm tree_sum: {e}")))?;
                let norm = global_n2[0].sqrt();
                if norm > 1e-12 {
                    let inv = 1.0 / norm;
                    for c in &mut cand {
                        *c *= inv;
                    }
                    new_cols.push(cand);
                }
            }
            if new_cols.is_empty() {
                break;
            }

            let k_add = new_cols.len();
            let mut add_mat = ComplexMatrix::zeros(local_len, k_add)?;
            for (j, col) in new_cols.iter().enumerate() {
                add_mat.column_mut(j).copy_from_slice(col);
            }
            let mut h_add_mat = ComplexMatrix::zeros(local_len, k_add)?;
            self.apply_block(comm, &add_mat, &mut h_add_mat)?;
            h_columns += k_add;

            for (j, col) in new_cols.into_iter().enumerate() {
                v_cols.push(col);
                hv_cols.push(h_add_mat.column(j).to_vec());
            }

            // Rayleigh–Ritz projection on expanded orthonormal subspace.
            let sub_dim = v_cols.len();
            let mut v_all = ComplexMatrix::zeros(local_len, sub_dim)?;
            let mut hv_all = ComplexMatrix::zeros(local_len, sub_dim)?;
            for j in 0..sub_dim {
                v_all.column_mut(j).copy_from_slice(&v_cols[j]);
                hv_all.column_mut(j).copy_from_slice(&hv_cols[j]);
            }
            let h_sub_local = if local_len > 0 {
                gemm(&v_all, MatrixOp::Adjoint, &hv_all, MatrixOp::Identity)?
            } else {
                ComplexMatrix::zeros(sub_dim, sub_dim)?
            };
            let send_h: Vec<f64> = h_sub_local
                .as_slice()
                .iter()
                .flat_map(|z| [z.re, z.im])
                .collect();
            let mut recv_h = vec![0.0_f64; 2 * sub_dim * sub_dim];
            comm.tree_sum_f64(&send_h, &mut recv_h)
                .map_err(|e| mpi_err(format!("polish_residuals h_sub tree_sum: {e}")))?;
            let h_sub_data: Vec<Complex64> = recv_h
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| Complex64::new(p[0], p[1]))
                .collect();
            let mut h_sub = ComplexMatrix::new(sub_dim, sub_dim, h_sub_data)?;
            symmetrize_hermitian(&mut h_sub)?;
            let (evals_all, evecs_all) = hermitian_eigh(&h_sub)?;

            let mut y_nb = ComplexMatrix::zeros(sub_dim, nbands)?;
            for b in 0..nbands {
                y_nb.column_mut(b).copy_from_slice(evecs_all.column(b));
            }
            cur_u = if local_len > 0 {
                gemm(&v_all, MatrixOp::Identity, &y_nb, MatrixOp::Identity)?
            } else {
                ComplexMatrix::zeros(0, nbands)?
            };
            cur_hx = if local_len > 0 {
                gemm(&hv_all, MatrixOp::Identity, &y_nb, MatrixOp::Identity)?
            } else {
                ComplexMatrix::zeros(0, nbands)?
            };
            cur_evals = evals_all[..nbands].to_vec();
            residuals = distributed_residual_norms(comm, &cur_u, &cur_hx, &cur_evals)?;
        }

        let converged = residuals.iter().map(|&r| r <= res_tol).collect();
        Ok(DistributedMixedBasisEigenSolve {
            eigenvalues: cur_evals,
            eigenvectors_local: cur_u,
            hx_local: cur_hx,
            residuals,
            converged,
            iterations,
            h_columns,
            restarts,
        })
    }

    fn assemble_dense_hamiltonian_counted<K: Collective>(
        &mut self,
        comm: &K,
    ) -> Result<(ComplexMatrix, usize), MixedBasisError> {
        let n = self.space.n_mixed();
        let mut h_mat = ComplexMatrix::zeros(n, n)?;
        let mut h_columns = 0usize;
        const BATCH: usize = 32;
        for start in (0..n).step_by(BATCH) {
            let end = (start + BATCH).min(n);
            let width = end - start;
            let mut basis_local = ComplexMatrix::zeros(self.local_rows.len(), width)?;
            for (loc_r, &g_r) in self.local_rows.iter().enumerate() {
                if g_r >= start && g_r < end {
                    basis_local[(loc_r, g_r - start)] = Complex64::new(1.0, 0.0);
                }
            }
            let mut h_local = ComplexMatrix::zeros(self.local_rows.len(), width)?;
            self.apply_block(comm, &basis_local, &mut h_local)?;
            h_columns += width;
            let h_global = self.gather_global_rows(comm, &h_local)?;
            for (j, col_idx) in (start..end).enumerate() {
                h_mat
                    .column_mut(col_idx)
                    .copy_from_slice(h_global.column(j));
            }
        }
        symmetrize_hermitian(&mut h_mat)?;
        Ok((h_mat, h_columns))
    }

    /// Helper to convert a `DistributedMixedBasisEigenSolve` into global `MixedBasisRefEigenSolve`
    /// when callers want the replicated eigenvectors.
    pub fn into_global_solve<K: Collective>(
        &self,
        comm: &K,
        sol: DistributedMixedBasisEigenSolve,
    ) -> Result<MixedBasisRefEigenSolve, MixedBasisError> {
        let eigenvectors = self.gather_global_rows(comm, &sol.eigenvectors_local)?;
        let hx = self.gather_global_rows(comm, &sol.hx_local)?;
        Ok(MixedBasisRefEigenSolve {
            eigenvalues: sol.eigenvalues,
            eigenvectors,
            hx,
            residuals: sol.residuals,
            converged: sol.converged,
            iterations: sol.iterations,
            h_columns: sol.h_columns,
            restarts: sol.restarts,
            record: None,
        })
    }
}

impl DistributedComplexOperator for DistributedMixedBasisHamiltonian {
    fn global_len(&self) -> usize {
        self.space.n_mixed()
    }

    fn local_rows(&self) -> &[usize] {
        &self.local_rows
    }

    fn worker_pool(&self) -> Option<Arc<WorkerPool>> {
        Some(self.pool.clone())
    }

    fn apply_block<K: Collective>(
        &mut self,
        comm: &K,
        x: &ComplexMatrix,
        out: &mut ComplexMatrix,
    ) -> Result<(), SolverError> {
        let local_n_pw = self.dist_pw.local_rows().len();
        let local_n_ao = self.ao_row_end - self.ao_row_start;
        let local_len = local_n_pw + local_n_ao;
        let m = x.cols();
        if x.rows() != local_len || out.rows() != local_len || out.cols() != m {
            return Err(SolverError::InvalidParameter(
                "distributed mixed_basis apply_block shape mismatch",
            ));
        }
        if m == 0 {
            return Ok(());
        }
        self.dist_pw.ensure_capacity(m)?;

        // 1) Split x into owned PW rows (local_n_pw × m) and owned AO rows (local_n_ao × m).
        let mut x_pw = ComplexMatrix::zeros(local_n_pw, m)?;
        for col in 0..m {
            x_pw.column_mut(col)
                .copy_from_slice(&x.column(col)[..local_n_pw]);
        }

        // 2) Distributed smooth-grid H_PW,PW * x_pw.
        let mut out_pw = ComplexMatrix::zeros(local_n_pw, m)?;
        self.dist_pw.apply_block(comm, &x_pw, &mut out_pw)?;

        // 3) AO coupling & H_AO,AO blocks.
        if let Some(cache) = &self.ao_cache {
            let n_ao = self.space.n_ao_kept();

            // Gather full x_ao (n_ao × m) across ranks via one tiny allgatherv_f64.
            // Pack as [ao_local][band] so concatenation produces [ao_global][band].
            let mut send_x_ao = vec![0.0_f64; 2 * local_n_ao * m];
            for loc_a in 0..local_n_ao {
                for b in 0..m {
                    let z = x[(local_n_pw + loc_a, b)];
                    let off = (loc_a * m + b) * 2;
                    send_x_ao[off] = z.re;
                    send_x_ao[off + 1] = z.im;
                }
            }
            let counts: Vec<usize> = self.ao_counts.iter().map(|&c| 2 * c * m).collect();
            let mut recv_x_ao = vec![0.0_f64; 2 * n_ao * m];
            comm.allgatherv_f64(&send_x_ao, &counts, &mut recv_x_ao)
                .map_err(|e| SolverError::Application(e.to_string()))?;
            let mut x_ao_full = ComplexMatrix::zeros(n_ao, m)?;
            for a in 0..n_ao {
                for b in 0..m {
                    let off = (a * m + b) * 2;
                    x_ao_full[(a, b)] = Complex64::new(recv_x_ao[off], recv_x_ao[off + 1]);
                }
            }

            // Ensure GemmWorkspace capacity for m columns.
            let need_rows = local_n_pw.max(n_ao).max(1);
            let need_cols = m.max(n_ao).max(1);
            if need_cols > self.gemm_cols || need_rows > self.gemm_rows {
                self.gemm_rows = need_rows.max(self.gemm_rows);
                self.gemm_cols = need_cols.max(self.gemm_cols);
                self.gemm_ws = GemmWorkspace::with_pool(
                    self.gemm_rows,
                    self.gemm_cols,
                    self.threads,
                    self.pool.clone(),
                )?;
            }

            // 3a) out_pw += h_pw_ao_owned * x_ao_full (purely local, 1/P flops)
            // 3b) pw_to_ao = sum_ranks (h_pw_ao_owned^† * x_pw) via one tiny tree_sum_f64
            //     carrying an agreed rank-local error flag in the trailing slot (zero extra collective).
            let mut local_err: Option<SolverError> = None;
            if local_n_pw > 0 {
                match (|| -> Result<(), SolverError> {
                    let mut pw_add = ComplexMatrix::zeros(local_n_pw, m)?;
                    self.gemm_ws.multiply_into_known_finite(
                        &cache.h_pw_ao_owned,
                        MatrixOp::Identity,
                        true,
                        &x_ao_full,
                        MatrixOp::Identity,
                        false,
                        &mut pw_add,
                    )?;
                    for (dst, &v) in out_pw.as_mut_slice().iter_mut().zip(pw_add.as_slice()) {
                        *dst += v;
                    }
                    Ok(())
                })() {
                    Ok(()) => {}
                    Err(e) => local_err = Some(e),
                }
            }

            let mut partial_ao = ComplexMatrix::zeros(n_ao, m)?;
            if local_err.is_none()
                && local_n_pw > 0
                && let Err(e) = self.gemm_ws.multiply_into_known_finite(
                    &cache.h_pw_ao_owned,
                    MatrixOp::Adjoint,
                    true,
                    &x_pw,
                    MatrixOp::Identity,
                    false,
                    &mut partial_ao,
                )
            {
                local_err = Some(e.into());
            }
            let payload_len = 2 * n_ao * m;
            let mut send_p = Vec::with_capacity(payload_len + 1);
            for z in partial_ao.as_slice() {
                send_p.push(z.re);
                send_p.push(z.im);
            }
            send_p.push(f64::from(local_err.is_some()));
            let mut recv_p = vec![0.0_f64; payload_len + 1];
            comm.tree_sum_f64(&send_p, &mut recv_p)
                .map_err(|e| SolverError::Application(e.to_string()))?;
            if let Some(e) = local_err {
                return Err(e);
            }
            if recv_p[payload_len] != 0.0 {
                return Err(SolverError::Application(
                    "distributed mixed_basis apply_block failed on another MPI rank".into(),
                ));
            }

            // 3c) out_ao_local = pw_to_ao[ao_row_start..ao_row_end] + h_ao_ao_owned * x_ao_full.
            let mut ao_from_ao = ComplexMatrix::zeros(local_n_ao, m)?;
            if local_n_ao > 0 {
                self.gemm_ws.multiply_into_known_finite(
                    &cache.h_ao_ao_owned,
                    MatrixOp::Identity,
                    true,
                    &x_ao_full,
                    MatrixOp::Identity,
                    false,
                    &mut ao_from_ao,
                )?;
            }

            for col in 0..m {
                let dst = out.column_mut(col);
                dst[..local_n_pw].copy_from_slice(out_pw.column(col));
                for loc_a in 0..local_n_ao {
                    let g_a = self.ao_row_start + loc_a;
                    let off = (col * n_ao + g_a) * 2;
                    let from_pw = Complex64::new(recv_p[off], recv_p[off + 1]);
                    dst[local_n_pw + loc_a] = from_pw + ao_from_ao[(loc_a, col)];
                }
            }
        } else {
            for col in 0..m {
                out.column_mut(col).copy_from_slice(out_pw.column(col));
            }
        }
        if let Some(hub) = &self.hubbard {
            hub.apply_add_distributed(comm, x, out)?;
        }
        Ok(())
    }
}

fn distributed_residual_norms<K: Collective>(
    comm: &K,
    u_local: &ComplexMatrix,
    hu_local: &ComplexMatrix,
    evals: &[f64],
) -> Result<Vec<f64>, MixedBasisError> {
    let nb = evals.len();
    let mut local_sq = vec![0.0_f64; nb];
    for (b, (&eps, sq)) in evals.iter().zip(local_sq.iter_mut()).enumerate() {
        let u = u_local.column(b);
        let hu = hu_local.column(b);
        let mut s = 0.0_f64;
        for (&ui, &hui) in u.iter().zip(hu) {
            let d = hui - eps * ui;
            s += d.norm_sqr();
        }
        *sq = s;
    }
    let mut global_sq = vec![0.0_f64; nb];
    comm.tree_sum_f64(&local_sq, &mut global_sq)
        .map_err(|e| mpi_err(format!("residual tree_sum: {e}")))?;
    Ok(global_sq.into_iter().map(f64::sqrt).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hamiltonian::Hamiltonian;
    use crate::mixed_basis::{
        AoEnrichmentMode, GaussianShellSpec, MixedBasisConfig, MixedBasisHamiltonian,
        MixedBasisSpecies,
    };
    use dft_geometry::{Atom, Cell};
    use dft_units::Hartree;
    use dft_upf::Pseudopotential;

    fn synthetic_upf_with_pswfc() -> Pseudopotential {
        let n = 64usize;
        let r: Vec<f64> = (0..n).map(|i| 0.05 * (i + 1) as f64).collect();
        let rab = vec![0.05_f64; n];
        let vloc: Vec<f64> = r.iter().map(|&x| -2.0 * (-x * x).exp()).collect();
        let chi_s: Vec<f64> = r.iter().map(|&x| x * (-1.1 * x * x).exp()).collect();
        let chi_p: Vec<f64> = r.iter().map(|&x| x * x * (-0.9 * x * x).exp()).collect();
        let beta_s: Vec<f64> = r.iter().map(|&x| x * (-1.5 * x * x).exp()).collect();
        let fmt_vals = |vals: &[f64]| -> String {
            vals.iter()
                .map(|v| format!("{v:.12e}"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        let rhoatom = vec![0.0_f64; n];
        let xml = format!(
            r#"<UPF version="2.0.1"><PP_INFO>synthetic</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="X" pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="PBE" z_valence="2.0" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="1" l_max_rho="0" l_local="-1" mesh_size="{n}" number_of_wfc="2" number_of_proj="1"/>
<PP_MESH dx="0.05" mesh="{n}" xmin="0" rmax="3.2" zmesh="1">
  <PP_R>{r}</PP_R>
  <PP_RAB>{rab}</PP_RAB>
</PP_MESH>
<PP_LOCAL>{vloc}</PP_LOCAL>
<PP_NONLOCAL>
  <PP_BETA.1 index="1" angular_momentum="0" cutoff_radius="3.2" cutoff_radius_index="{n}">{beta}</PP_BETA.1>
  <PP_DIJ>0.4</PP_DIJ>
</PP_NONLOCAL>
<PP_RHOATOM>{rhoatom}</PP_RHOATOM>
<PP_PSWFC>
  <PP_CHI.1 l="0" label="s" occupation="2.0">{chi_s}</PP_CHI.1>
  <PP_CHI.2 l="1" label="p" occupation="0.0">{chi_p}</PP_CHI.2>
</PP_PSWFC>
</UPF>"#,
            n = n,
            r = fmt_vals(&r),
            rab = fmt_vals(&rab),
            vloc = fmt_vals(&vloc),
            beta = fmt_vals(&beta_s),
            rhoatom = fmt_vals(&rhoatom),
            chi_s = fmt_vals(&chi_s),
            chi_p = fmt_vals(&chi_p),
        );
        dft_upf::parse_upf(&xml).expect("parse synthetic UPF")
    }

    #[test]
    fn distributed_mixed_basis_operator_and_davidson_match_aug_reference_across_ranks() {
        let cell =
            Cell::from_user_rows_bohr([[7.2, 0.3, 0.0], [0.2, 6.8, -0.15], [0.0, 0.25, 7.5]])
                .unwrap();
        let atoms = vec![
            Atom::new("X", [0.15, 0.20, 0.25]),
            Atom::new("X", [0.62, 0.58, 0.61]),
        ];
        let upf = synthetic_upf_with_pswfc();
        let mb_species = vec![MixedBasisSpecies {
            label: "X",
            potential: &upf,
        }];
        let positions: Vec<[f64; 3]> = atoms
            .iter()
            .map(|a| cell.fractional_to_cartesian_bohr(a.fractional_position))
            .collect();
        let phys_species = vec![crate::hamiltonian::Species {
            potential: &upf,
            positions_bohr: &positions,
        }];
        let vol = cell.volume_bohr3();

        let ecut_pw = 1.6_f64;
        let ecut_aug = 3.2_f64;
        let density_basis_pw =
            PlaneWaveBasis::new(&cell, Hartree(4.0 * ecut_pw * (1.0 + 1e-10))).unwrap();
        let density_basis_aug = PlaneWaveBasis::new(&cell, Hartree(4.0 * ecut_aug)).unwrap();

        for k in [[0.0, 0.0, 0.0], [0.19, -0.27, 0.11]] {
            let basis_pw = PlaneWaveBasis::at_k(&cell, Hartree(ecut_pw), k).unwrap();
            let basis_aug = PlaneWaveBasis::at_k(&cell, Hartree(ecut_aug), k).unwrap();
            let grid_pw = FftGridSpec::new(&basis_pw, &density_basis_pw, None).unwrap();
            let grid_aug = FftGridSpec::new(&basis_aug, &density_basis_aug, None).unwrap();
            assert_ne!(grid_pw.dims(), grid_aug.dims());

            let dims = grid_aug.dims();
            let v1 = Array3::from_shape_fn(dims, |(i, j, l)| {
                0.35 * (std::f64::consts::TAU * i as f64 / dims[0] as f64).cos()
                    - 0.22 * (std::f64::consts::TAU * j as f64 / dims[1] as f64).sin()
                    + 0.14 * (std::f64::consts::TAU * l as f64 / dims[2] as f64).cos()
                    - 0.17
            });
            let v2 = Array3::from_shape_fn(dims, |(i, j, l)| {
                -0.18 * (std::f64::consts::TAU * (i + j) as f64 / dims[0] as f64).sin()
                    + 0.29 * (std::f64::consts::TAU * l as f64 / dims[2] as f64).cos()
                    + 0.08
            });

            for mode in [
                AoEnrichmentMode::Pswfc,
                AoEnrichmentMode::ContractedGaussian(vec![GaussianShellSpec {
                    species: "X".into(),
                    l: 0,
                    alpha_bohr_inv2: 0.9,
                }]),
            ] {
                let cfg = MixedBasisConfig {
                    ecut_aug_ha: ecut_aug,
                    overlap_threshold: 1e-8,
                    enrichment: mode,
                    dense_solver_max_dim: 0,
                    ..MixedBasisConfig::new(ecut_aug)
                };
                let space =
                    MixedBasisSpace::new(&cell, &basis_pw, &basis_aug, &atoms, &mb_species, &cfg)
                        .unwrap();
                assert!(space.n_ao_kept() > 0);
                let n_m = space.n_mixed();
                let nbands = 4usize;

                // Exact augmentation reference Q^† H_aug Q on v1 and v2.
                let nl_aug_ref = NonlocalOperator::new(&basis_aug, vol, &phys_species).unwrap();
                let ham_aug_ref = Hamiltonian::new_with_grid(
                    &basis_aug,
                    grid_aug.clone(),
                    v1.clone(),
                    nl_aug_ref,
                )
                .unwrap();
                let mut ref_mb = MixedBasisHamiltonian::new(ham_aug_ref, space.clone(), 0).unwrap();

                let mut u_test = ComplexMatrix::zeros(n_m, 3).unwrap();
                for col in 0..3 {
                    for row in 0..n_m {
                        u_test[(row, col)] = Complex64::new(
                            ((row * 11 + col * 7 + 1) as f64 * 0.13).sin(),
                            ((row * 5 + col * 13 + 2) as f64 * 0.17).cos(),
                        );
                    }
                }
                let hu_ref_v1 = ref_mb.apply_block(&u_test).unwrap();
                ref_mb.set_local_potential(v2.clone()).unwrap();
                let hu_ref_v2 = ref_mb.apply_block(&u_test).unwrap();

                // Exact dense eigenvalues on v2 for Davidson parity check.
                let h_dense = ref_mb.assemble_dense_hamiltonian().unwrap();
                let (evals_dense, _) = hermitian_eigh(&h_dense).unwrap();
                let (start_basis, _) = space
                    .build_atomic_start_basis(&cell, &basis_pw, &atoms, &mb_species, nbands + 4)
                    .unwrap();

                for ranks in [1usize, 2, 3, 4] {
                    let per_rank = dft_mpi::simulate(ranks, |comm| {
                        let pool = WorkerPool::new(1).unwrap();
                        let nl_pw = NonlocalOperator::new(&basis_pw, vol, &phys_species).unwrap();
                        let nl_aug = NonlocalOperator::new(&basis_aug, vol, &phys_species).unwrap();
                        let mut dist = DistributedMixedBasisHamiltonian::new(
                            comm,
                            &basis_pw,
                            &grid_pw,
                            &nl_pw,
                            &basis_aug,
                            &grid_aug,
                            &nl_aug,
                            &density_basis_pw,
                            space.clone(),
                            0,
                            8,
                            1,
                            pool,
                        )
                        .unwrap();
                        dist.set_local_potential(comm, &v1).unwrap();
                        let u_loc = dist.slice_global_rows(&u_test).unwrap();
                        let mut hu_loc = ComplexMatrix::zeros(u_loc.rows(), u_test.cols()).unwrap();
                        dist.apply_block(comm, &u_loc, &mut hu_loc).unwrap();
                        let hu_v1 = dist.gather_global_rows(comm, &hu_loc).unwrap();

                        dist.set_local_potential(comm, &v2).unwrap();
                        dist.apply_block(comm, &u_loc, &mut hu_loc).unwrap();
                        let hu_v2 = dist.gather_global_rows(comm, &hu_loc).unwrap();

                        let (u0_loc, hu0_loc, _) = dist
                            .rayleigh_ritz_start(comm, &start_basis, nbands)
                            .unwrap();
                        let mut opts = RefDavidsonOptions::new(nbands, 1e-13, nbands);
                        opts.capacity = (4 * nbands).min(n_m);
                        opts.max_iterations = 80;
                        let solved = dist
                            .solve_reference_davidson(comm, &u0_loc, Some(&hu0_loc), opts)
                            .unwrap();
                        (hu_v1, hu_v2, solved.eigenvalues, solved.residuals)
                    });

                    for (r, (hu_v1, hu_v2, evals_dav, res_dav)) in per_rank.into_iter().enumerate()
                    {
                        let err1 = hu_v1
                            .as_slice()
                            .iter()
                            .zip(hu_ref_v1.as_slice())
                            .map(|(a, b)| (*a - *b).norm())
                            .fold(0.0_f64, f64::max);
                        let err2 = hu_v2
                            .as_slice()
                            .iter()
                            .zip(hu_ref_v2.as_slice())
                            .map(|(a, b)| (*a - *b).norm())
                            .fold(0.0_f64, f64::max);
                        let eig_err = evals_dav
                            .iter()
                            .zip(&evals_dense[..nbands])
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0_f64, f64::max);
                        assert!(
                            err1 < 1e-13,
                            "k={k:?} ranks={ranks} r={r} v1 err={err1:.3e}"
                        );
                        assert!(
                            err2 < 1e-13,
                            "k={k:?} ranks={ranks} r={r} v2 err={err2:.3e}"
                        );
                        assert!(
                            eig_err < 1e-11,
                            "k={k:?} ranks={ranks} r={r} eig err={eig_err:.3e}"
                        );
                        assert!(
                            res_dav.iter().all(|&rv| rv < 1e-6),
                            "k={k:?} ranks={ranks} r={r} residuals={res_dav:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn distributed_nonlocal_and_pulay_forces_match_serial_reference() {
        use crate::forces as force_terms;
        use crate::mixed_basis::pulay_forces_at_k;

        let cell =
            Cell::from_user_rows_bohr([[7.2, 0.3, 0.0], [0.2, 6.8, -0.15], [0.0, 0.25, 7.5]])
                .unwrap();
        let atoms = vec![
            Atom::new("X", [0.15, 0.20, 0.25]),
            Atom::new("X", [0.62, 0.58, 0.61]),
        ];
        let upf = synthetic_upf_with_pswfc();
        let mb_species = vec![MixedBasisSpecies {
            label: "X",
            potential: &upf,
        }];
        let positions: Vec<[f64; 3]> = atoms
            .iter()
            .map(|a| cell.fractional_to_cartesian_bohr(a.fractional_position))
            .collect();
        let phys_species = vec![crate::hamiltonian::Species {
            potential: &upf,
            positions_bohr: &positions,
        }];
        let vol = cell.volume_bohr3();

        let ecut_pw = 1.6_f64;
        let ecut_aug = 3.2_f64;
        let density_basis_aug = PlaneWaveBasis::new(&cell, Hartree(4.0 * ecut_aug)).unwrap();

        for k in [[0.0, 0.0, 0.0], [0.19, -0.27, 0.11]] {
            let basis_pw = PlaneWaveBasis::at_k(&cell, Hartree(ecut_pw), k).unwrap();
            let basis_aug = PlaneWaveBasis::at_k(&cell, Hartree(ecut_aug), k).unwrap();
            let grid_aug = FftGridSpec::new(&basis_aug, &density_basis_aug, None).unwrap();
            let dims = grid_aug.dims();
            let v_eff = Array3::from_shape_fn(dims, |(i, j, l)| {
                0.35 * (std::f64::consts::TAU * i as f64 / dims[0] as f64).cos()
                    - 0.22 * (std::f64::consts::TAU * j as f64 / dims[1] as f64).sin()
                    + 0.14 * (std::f64::consts::TAU * l as f64 / dims[2] as f64).cos()
                    - 0.17
            });

            // Test both full-rank (FailClosed) and truncated (ExactDaleckiiKrein) spaces.
            let space_full = MixedBasisSpace::new(
                &cell,
                &basis_pw,
                &basis_aug,
                &atoms,
                &mb_species,
                &MixedBasisConfig {
                    ecut_aug_ha: ecut_aug,
                    overlap_threshold: 1e-8,
                    enrichment: AoEnrichmentMode::Pswfc,
                    ..MixedBasisConfig::new(ecut_aug)
                },
            )
            .unwrap();
            assert!(space_full.dropped_indices().is_empty());

            // Pick a threshold cleanly between the smallest and largest Schur eigenvalues
            // so ExactDaleckiiKrein truncation correction is exercised.
            let mut sorted_eigs = space_full.eigs_all().to_vec();
            sorted_eigs.sort_by(|a, b| a.total_cmp(b));
            let trunc_thresh = 0.5 * (sorted_eigs[0] + sorted_eigs[sorted_eigs.len() - 1]);
            let space_trunc = MixedBasisSpace::new(
                &cell,
                &basis_pw,
                &basis_aug,
                &atoms,
                &mb_species,
                &MixedBasisConfig {
                    ecut_aug_ha: ecut_aug,
                    overlap_threshold: trunc_thresh,
                    enrichment: AoEnrichmentMode::Pswfc,
                    truncation_force_policy: TruncationForcePolicy::ExactDaleckiiKrein,
                    ..MixedBasisConfig::new(ecut_aug)
                },
            )
            .unwrap();
            assert!(!space_trunc.dropped_indices().is_empty());
            assert!(space_trunc.n_ao_kept() > 0);

            for (space, policy) in [
                (&space_full, TruncationForcePolicy::FailClosed),
                (&space_trunc, TruncationForcePolicy::ExactDaleckiiKrein),
            ] {
                let nl_ref = NonlocalOperator::new(&basis_aug, vol, &phys_species).unwrap();
                let ham_ref =
                    Hamiltonian::new_with_grid(&basis_aug, grid_aug.clone(), v_eff.clone(), nl_ref)
                        .unwrap();
                let mb_ref =
                    MixedBasisHamiltonian::new(ham_ref, space.clone(), space.n_mixed()).unwrap();
                let h_dense = mb_ref.assemble_dense_hamiltonian().unwrap();
                let (evals_all, evecs_all) = hermitian_eigh(&h_dense).unwrap();
                let nb = 3usize;
                let mut u_mixed = ComplexMatrix::zeros(space.n_mixed(), nb).unwrap();
                for b in 0..nb {
                    u_mixed.column_mut(b).copy_from_slice(evecs_all.column(b));
                }
                let evals = &evals_all[..nb];
                let occs = [2.0, 1.3, 0.0];
                let weight_k = 0.37;
                let psi_aug = space.lift_block(&u_mixed).unwrap();
                let w_occ: Vec<f64> = occs.iter().map(|&f| f * weight_k).collect();

                let nl_ref_op = NonlocalOperator::new(&basis_aug, vol, &phys_species).unwrap();
                let ref_nl =
                    force_terms::nonlocal(&nl_ref_op, &basis_aug, &psi_aug, &w_occ).unwrap();
                let ref_ham = Hamiltonian::new_with_grid(
                    &basis_aug,
                    grid_aug.clone(),
                    v_eff.clone(),
                    nl_ref_op,
                )
                .unwrap();
                let ref_pulay =
                    pulay_forces_at_k(space, &ref_ham, &u_mixed, evals, &occs, weight_k, policy)
                        .unwrap();

                for ranks in [1usize, 2, 3, 4] {
                    for pass_u in [true, false] {
                        let per_rank = dft_mpi::simulate(ranks, |comm| {
                            let pool = WorkerPool::new(1).unwrap();
                            let aug_range = owned_aug_rows_range(
                                basis_aug.vectors().len(),
                                comm.rank(),
                                comm.size(),
                            );
                            let my_rows: Vec<usize> = aug_range.clone().collect();
                            let nl_owned = NonlocalOperator::new_owned_rows_only_with_rule(
                                &basis_aug,
                                vol,
                                &phys_species,
                                dft_upf::radial::RadialEvenRule::Simpson3_8,
                                &my_rows,
                            )
                            .unwrap();
                            nonlocal_and_pulay_forces_at_k_distributed(
                                comm,
                                space,
                                &basis_aug,
                                grid_aug.clone(),
                                v_eff.clone(),
                                &nl_owned,
                                aug_range,
                                &psi_aug,
                                pass_u.then_some(&u_mixed),
                                pass_u,
                                evals,
                                &occs,
                                weight_k,
                                policy,
                                1,
                                pool,
                            )
                            .unwrap()
                        });
                        for (r, (nl_got, pulay_got)) in per_rank.into_iter().enumerate() {
                            let max_nl = nl_got
                                .iter()
                                .flatten()
                                .zip(ref_nl.iter().flatten())
                                .map(|(a, b)| (a - b).abs())
                                .fold(0.0_f64, f64::max);
                            let max_pulay = pulay_got
                                .iter()
                                .flatten()
                                .zip(ref_pulay.iter().flatten())
                                .map(|(a, b)| (a - b).abs())
                                .fold(0.0_f64, f64::max);
                            assert!(
                                max_nl < 1e-13,
                                "k={k:?} policy={policy:?} ranks={ranks} pass_u={pass_u} r={r} max_nl={max_nl:.3e}"
                            );
                            assert!(
                                max_pulay < 1e-13,
                                "k={k:?} policy={policy:?} ranks={ranks} pass_u={pass_u} r={r} max_pulay={max_pulay:.3e}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn row_distributed_space_operator_lift_project_and_forces_match_serial_reference() {
        use crate::forces as force_terms;
        use crate::mixed_basis::pulay_forces_at_k;

        let cell =
            Cell::from_user_rows_bohr([[7.2, 0.3, 0.0], [0.2, 6.8, -0.15], [0.0, 0.25, 7.5]])
                .unwrap();
        let atoms = vec![
            Atom::new("X", [0.15, 0.20, 0.25]),
            Atom::new("X", [0.62, 0.58, 0.61]),
        ];
        let upf = synthetic_upf_with_pswfc();
        let mb_species = vec![MixedBasisSpecies {
            label: "X",
            potential: &upf,
        }];
        let positions: Vec<[f64; 3]> = atoms
            .iter()
            .map(|a| cell.fractional_to_cartesian_bohr(a.fractional_position))
            .collect();
        let phys_species = vec![crate::hamiltonian::Species {
            potential: &upf,
            positions_bohr: &positions,
        }];
        let vol = cell.volume_bohr3();

        let ecut_pw = 1.6_f64;
        let ecut_aug = 3.2_f64;
        let density_basis_aug = PlaneWaveBasis::new(&cell, Hartree(4.0 * ecut_aug)).unwrap();

        for k in [[0.0, 0.0, 0.0], [0.19, -0.27, 0.11]] {
            let basis_pw = PlaneWaveBasis::at_k(&cell, Hartree(ecut_pw), k).unwrap();
            let basis_aug = PlaneWaveBasis::at_k(&cell, Hartree(ecut_aug), k).unwrap();
            let grid_aug = FftGridSpec::new(&basis_aug, &density_basis_aug, None).unwrap();
            let grid_pw =
                FftGridSpec::new(&basis_pw, &density_basis_aug, Some(grid_aug.dims())).unwrap();
            let dims = grid_aug.dims();
            let v_eff = Array3::from_shape_fn(dims, |(i, j, l)| {
                0.35 * (std::f64::consts::TAU * i as f64 / dims[0] as f64).cos()
                    - 0.22 * (std::f64::consts::TAU * j as f64 / dims[1] as f64).sin()
                    + 0.14 * (std::f64::consts::TAU * l as f64 / dims[2] as f64).cos()
                    - 0.17
            });

            let cfg_full = MixedBasisConfig {
                ecut_aug_ha: ecut_aug,
                overlap_threshold: 1e-8,
                enrichment: AoEnrichmentMode::Pswfc,
                ..MixedBasisConfig::new(ecut_aug)
            };
            let space_full =
                MixedBasisSpace::new(&cell, &basis_pw, &basis_aug, &atoms, &mb_species, &cfg_full)
                    .unwrap();
            let mut sorted_eigs = space_full.eigs_all().to_vec();
            sorted_eigs.sort_by(|a, b| a.total_cmp(b));
            let trunc_thresh = 0.5 * (sorted_eigs[0] + sorted_eigs[sorted_eigs.len() - 1]);
            let cfg_trunc = MixedBasisConfig {
                ecut_aug_ha: ecut_aug,
                overlap_threshold: trunc_thresh,
                enrichment: AoEnrichmentMode::Pswfc,
                truncation_force_policy: TruncationForcePolicy::ExactDaleckiiKrein,
                ..MixedBasisConfig::new(ecut_aug)
            };
            let space_trunc = MixedBasisSpace::new(
                &cell,
                &basis_pw,
                &basis_aug,
                &atoms,
                &mb_species,
                &cfg_trunc,
            )
            .unwrap();

            for (space_ref, cfg, policy) in [
                (&space_full, &cfg_full, TruncationForcePolicy::FailClosed),
                (
                    &space_trunc,
                    &cfg_trunc,
                    TruncationForcePolicy::ExactDaleckiiKrein,
                ),
            ] {
                let nl_ref = NonlocalOperator::new(&basis_aug, vol, &phys_species).unwrap();
                let ham_ref =
                    Hamiltonian::new_with_grid(&basis_aug, grid_aug.clone(), v_eff.clone(), nl_ref)
                        .unwrap();
                let mb_ref =
                    MixedBasisHamiltonian::new(ham_ref, space_ref.clone(), space_ref.n_mixed())
                        .unwrap();
                let h_dense = mb_ref.assemble_dense_hamiltonian().unwrap();
                let (evals_all, evecs_all) = hermitian_eigh(&h_dense).unwrap();
                let nb = 3usize;
                let mut u_mixed = ComplexMatrix::zeros(space_ref.n_mixed(), nb).unwrap();
                for b in 0..nb {
                    u_mixed.column_mut(b).copy_from_slice(evecs_all.column(b));
                }
                let evals = &evals_all[..nb];
                let occs = [2.0, 1.3, 0.0];
                let weight_k = 0.37;
                let psi_ref = space_ref.lift_block(&u_mixed).unwrap();
                let w_occ: Vec<f64> = occs.iter().map(|&f| f * weight_k).collect();

                let nl_ref_op = NonlocalOperator::new(&basis_aug, vol, &phys_species).unwrap();
                let ref_nl =
                    force_terms::nonlocal(&nl_ref_op, &basis_aug, &psi_ref, &w_occ).unwrap();
                let ref_ham = Hamiltonian::new_with_grid(
                    &basis_aug,
                    grid_aug.clone(),
                    v_eff.clone(),
                    nl_ref_op,
                )
                .unwrap();
                let ref_pulay = pulay_forces_at_k(
                    space_ref, &ref_ham, &u_mixed, evals, &occs, weight_k, policy,
                )
                .unwrap();

                for ranks in [2usize, 3, 4] {
                    let per_rank = dft_mpi::simulate(ranks, |comm| {
                        let pool = WorkerPool::new(1).unwrap();
                        let space_row = MixedBasisSpace::new_row_distributed(
                            comm,
                            &cell,
                            &basis_pw,
                            &basis_aug,
                            &atoms,
                            &mb_species,
                            cfg,
                        )
                        .unwrap();
                        assert!(space_row.is_comp_distributed());
                        assert_eq!(space_row.n_ao_kept(), space_ref.n_ao_kept());
                        assert_eq!(
                            space_row.phi_comp().rows(),
                            space_row.comp_row_range().len()
                        );
                        assert_eq!(space_row.chi().rows(), space_row.comp_row_range().len());

                        // Project gauge-invariant psi_ref into space_row's own orthonormal AO
                        // gauge (degenerate S_tilde eigenspaces may differ by a unitary rotation
                        // across reduction orders), then verify exact lift/project/band-slice parity.
                        let u_row = space_row.project_block_mpi(comm, &psi_ref).unwrap();
                        let psi_got = space_row.lift_block_distributed(comm, &u_row).unwrap();
                        let max_lift = psi_got
                            .as_slice()
                            .iter()
                            .zip(psi_ref.as_slice())
                            .map(|(a, b)| (*a - *b).norm())
                            .fold(0.0_f64, f64::max);
                        assert!(max_lift < 1e-13, "lift mismatch {max_lift:.3e}");

                        let b_counts = dft_mpi::block_counts(nb, comm.size());
                        let b_disps = dft_mpi::block_displacements(&b_counts);
                        let psi_slice = space_row
                            .lift_band_slice_distributed(comm, &u_row, &b_counts, &b_disps)
                            .unwrap();
                        let my_s = b_disps[comm.rank()];
                        let my_c = b_counts[comm.rank()];
                        for loc in 0..my_c {
                            let max_sl = psi_slice
                                .column(loc)
                                .iter()
                                .zip(psi_ref.column(my_s + loc))
                                .map(|(a, b)| (*a - *b).norm())
                                .fold(0.0_f64, f64::max);
                            assert!(max_sl < 1e-13, "band slice lift mismatch {max_sl:.3e}");
                        }

                        // Verify DistributedMixedBasisHamiltonian + streaming psi_chi setup.
                        let owned_pw =
                            owned_pw_rows_for_grid(&grid_pw, comm.rank(), comm.size()).unwrap();
                        let nl_pw = NonlocalOperator::new_owned_rows_only_with_rule(
                            &basis_pw,
                            vol,
                            &phys_species,
                            dft_upf::radial::RadialEvenRule::Simpson3_8,
                            &owned_pw,
                        )
                        .unwrap();
                        let aug_range = owned_aug_rows_range(
                            basis_aug.vectors().len(),
                            comm.rank(),
                            comm.size(),
                        );
                        let my_rows: Vec<usize> = aug_range.clone().collect();
                        let nl_aug = NonlocalOperator::new_owned_rows_only_with_rule(
                            &basis_aug,
                            vol,
                            &phys_species,
                            dft_upf::radial::RadialEvenRule::Simpson3_8,
                            &my_rows,
                        )
                        .unwrap();
                        let mut dist_ham = DistributedMixedBasisHamiltonian::new(
                            comm,
                            &basis_pw,
                            &grid_pw,
                            &nl_pw,
                            &basis_aug,
                            &grid_aug,
                            &nl_aug,
                            &density_basis_aug,
                            space_row.clone(),
                            0,
                            (4 * nb).min(space_row.n_mixed()),
                            1,
                            pool.clone(),
                        )
                        .unwrap();
                        dist_ham.set_local_potential(comm, &v_eff).unwrap();
                        let mut start = ComplexMatrix::zeros(space_row.n_mixed(), nb).unwrap();
                        for b in 0..nb {
                            start[(b, b)] = Complex64::new(1.0, 0.0);
                        }
                        let (u0, hu0, _) = dist_ham.rayleigh_ritz_start(comm, &start, nb).unwrap();
                        let mut opts = RefDavidsonOptions::new(nb, 1e-13, nb);
                        opts.first_step = true;
                        opts.capacity = (4 * nb).min(space_row.n_mixed());
                        opts.max_iterations = 40;
                        let sol = dist_ham
                            .solve_reference_davidson(comm, &u0, Some(&hu0), opts)
                            .unwrap();
                        let max_ev = sol
                            .eigenvalues
                            .iter()
                            .zip(evals)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0_f64, f64::max);
                        assert!(
                            max_ev < 1e-11,
                            "k={k:?} policy={policy:?} ranks={ranks} max_ev={max_ev:.3e}"
                        );

                        // Verify row-distributed nonlocal + Pulay forces.
                        let (nl_got, pulay_got) = nonlocal_and_pulay_forces_at_k_distributed(
                            comm,
                            &space_row,
                            &basis_aug,
                            grid_aug.clone(),
                            v_eff.clone(),
                            &nl_aug,
                            aug_range,
                            &psi_ref,
                            Some(&u_row),
                            true,
                            evals,
                            &occs,
                            weight_k,
                            policy,
                            1,
                            pool,
                        )
                        .unwrap();
                        (space_row.comp_row_range().len(), nl_got, pulay_got)
                    });
                    let total_rows: usize = per_rank.iter().map(|(c, _, _)| *c).sum();
                    assert_eq!(total_rows, space_ref.n_comp());
                    for (r, (_, nl_got, pulay_got)) in per_rank.into_iter().enumerate() {
                        let max_nl = nl_got
                            .iter()
                            .flatten()
                            .zip(ref_nl.iter().flatten())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0_f64, f64::max);
                        let max_pulay = pulay_got
                            .iter()
                            .flatten()
                            .zip(ref_pulay.iter().flatten())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0_f64, f64::max);
                        assert!(
                            max_nl < 1e-13,
                            "row-dist k={k:?} policy={policy:?} ranks={ranks} r={r} max_nl={max_nl:.3e}"
                        );
                        assert!(
                            max_pulay < 1e-13,
                            "row-dist k={k:?} policy={policy:?} ranks={ranks} r={r} max_pulay={max_pulay:.3e}"
                        );
                    }
                }
            }
        }
    }
}
