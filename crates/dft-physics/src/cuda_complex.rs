//! Resident GPU norm-conserving complex Bloch Hamiltonian, band density
//! accumulation, and hybrid spectral PBE field evaluation (P1.c).
//!
//! Uses only the safe neutral `dft_numerics::cuda_backend` facade (no raw CUDA
//! pointers). Pointwise PBE XC evaluation delegates directly to the exact host
//! [`crate::gga::distributed::evaluate_pbe_pointwise_unpolarized`] (`xcx` +
//! PW92) on one contiguous `(rho_eff, sigma)` batch per field evaluation.

use crate::{
    PhysicsError,
    distributed_complex::NcComplexSnapshot,
    gga::{
        DENSITY_THRESHOLD,
        distributed::{
            PointwisePbeOut, evaluate_pbe_pointwise_unpolarized, gga_derivative_multiplier,
        },
    },
    pbe_pw92::Pw92Prefactor,
};
use dft_geometry::Cell;
use dft_numerics::{
    cuda_backend::{BackendError, DeviceBuffer, DeviceComplexMatrix, Session},
    linalg::MatrixOp,
};
use dft_solvers::SolverError;
use num_complex::Complex64;
use std::{f64::consts::PI, sync::Arc};

fn solver_err(e: BackendError) -> SolverError {
    SolverError::Application(format!("cuda backend: {e}"))
}

fn physics_err(e: BackendError) -> PhysicsError {
    PhysicsError::Xc(format!("cuda backend: {e}"))
}

/// Validate that `plane_offsets` is a bijection on `0..grid_points`.
/// Returns `Ok(None)` when `plane_offsets` is the identity `0..grid_points`,
/// or `Ok(Some(offsets_u32))` for a nontrivial permutation (e.g. `first_axis == 1`).
pub fn validate_plane_permutation(
    plane_offsets: &[usize],
    grid_points: usize,
) -> Result<Option<Vec<u32>>, SolverError> {
    if plane_offsets.len() != grid_points || grid_points > u32::MAX as usize {
        return Err(SolverError::InvalidParameter(
            "cuda plane_offsets length mismatch",
        ));
    }
    let mut identity = true;
    let mut seen = vec![false; grid_points];
    let mut out = Vec::with_capacity(grid_points);
    for (idx, &dst) in plane_offsets.iter().enumerate() {
        if dst >= grid_points || seen[dst] {
            return Err(SolverError::InvalidParameter(
                "cuda plane_offsets is not a bijection",
            ));
        }
        seen[dst] = true;
        if dst != idx {
            identity = false;
        }
        out.push(dst as u32);
    }
    Ok((!identity).then_some(out))
}

/// Precomputed reciprocal Coulomb factors `4*pi / |G|^2` with `G = 0` zeroed,
/// matching `dft_engine::refscf::map::fields_with_budget` exactly.
pub fn coulomb_multiplier_grid(dims: [usize; 3], cell: &Cell) -> Vec<f64> {
    let n: usize = dims.iter().product();
    let b = cell.reciprocal_columns_inverse_bohr();
    let mut out = vec![0.0; n];
    for (g, slot) in out.iter_mut().enumerate().skip(1) {
        let ijk = [g / (dims[1] * dims[2]), g / dims[2] % dims[1], g % dims[2]];
        let m: [i32; 3] = std::array::from_fn(|a| {
            if ijk[a] <= (dims[a] - 1) / 2 {
                ijk[a] as i32
            } else {
                ijk[a] as i32 - dims[a] as i32
            }
        });
        let g2: f64 = (0..3)
            .map(|i| {
                (0..3)
                    .map(|j| b[i][j] * f64::from(m[j]))
                    .sum::<f64>()
                    .powi(2)
            })
            .sum();
        *slot = 4.0 * PI / g2;
    }
    out
}

/// Precomputed Cartesian spectral gradient multipliers `G_a` (axis-major `3 * N`)
/// with even-axis Nyquist components zeroed BEFORE multiplying by `B`.
pub fn grad_multiplier_grids(dims: [usize; 3], cell: &Cell) -> Vec<f64> {
    let n: usize = dims.iter().product();
    let b = cell.reciprocal_columns_inverse_bohr();
    let mut out = vec![0.0; 3 * n];
    for axis in 0..3 {
        let slice = &mut out[axis * n..(axis + 1) * n];
        for (g, slot) in slice.iter_mut().enumerate() {
            *slot = gga_derivative_multiplier(dims, g, b, axis);
        }
    }
    out
}

/// Packed device-resident block-diagonal nonlocal coupling `D` for one k-point.
pub struct DeviceCouplingBlocks {
    pub atom_offsets: DeviceBuffer<u32>,
    pub atom_counts: DeviceBuffer<u32>,
    pub d_offsets: DeviceBuffer<u32>,
    pub d_values: DeviceBuffer<f64>,
    pub atom_count: usize,
    pub projector_count: usize,
}

impl DeviceCouplingBlocks {
    pub fn upload(
        session: &mut Session,
        channels: &[usize],
        couplings: &[Vec<f64>],
    ) -> Result<Self, SolverError> {
        if channels.len() != couplings.len() {
            return Err(SolverError::InvalidParameter("cuda coupling atom mismatch"));
        }
        let mut atom_offsets = Vec::with_capacity(channels.len());
        let mut atom_counts = Vec::with_capacity(channels.len());
        let mut d_offsets = Vec::with_capacity(channels.len());
        let mut d_values = Vec::new();
        let mut p_off = 0usize;
        let mut d_off = 0usize;
        for (&count, block) in channels.iter().zip(couplings) {
            if block.len() != count * count || block.iter().any(|v| !v.is_finite()) {
                return Err(SolverError::InvalidParameter(
                    "cuda invalid D coupling block",
                ));
            }
            atom_offsets.push(
                u32::try_from(p_off).map_err(|_| SolverError::InvalidParameter("p overflow"))?,
            );
            atom_counts.push(
                u32::try_from(count).map_err(|_| SolverError::InvalidParameter("c overflow"))?,
            );
            d_offsets.push(
                u32::try_from(d_off).map_err(|_| SolverError::InvalidParameter("d overflow"))?,
            );
            d_values.extend_from_slice(block);
            p_off += count;
            d_off += count * count;
        }
        Ok(Self {
            atom_offsets: session.upload_u32(&atom_offsets).map_err(solver_err)?,
            atom_counts: session.upload_u32(&atom_counts).map_err(solver_err)?,
            d_offsets: session.upload_u32(&d_offsets).map_err(solver_err)?,
            d_values: session.upload_f64(&d_values).map_err(solver_err)?,
            atom_count: channels.len(),
            projector_count: p_off,
        })
    }
}

/// Shared per-run GPU scratch for all k-point [`CudaComplexHamiltonian`] instances
/// on a single rank (one k-point executes at a time).
pub struct CudaHamiltonianScratch {
    pub tile_width: usize,
    pub grid_points: usize,
    pub fft_box: DeviceBuffer<Complex64>,
    pub d_u: Option<DeviceComplexMatrix>,
    pub d_w: Option<DeviceComplexMatrix>,
    pub d_weights: DeviceBuffer<f64>,
    pub h_weights_pad: Vec<f64>,
    pub d_delta_v: DeviceBuffer<f64>,
}

impl CudaHamiltonianScratch {
    pub fn new(
        session: &mut Session,
        grid_points: usize,
        tile_width: usize,
        projector_count: usize,
        max_cols: usize,
    ) -> Result<Self, SolverError> {
        if grid_points == 0 || tile_width == 0 || max_cols == 0 {
            return Err(SolverError::InvalidParameter("cuda scratch dimensions"));
        }
        let fft_elems = grid_points
            .checked_mul(tile_width)
            .ok_or(SolverError::InvalidParameter("cuda fft scratch overflow"))?;
        let fft_box = session.alloc_c64(fft_elems).map_err(solver_err)?;
        let (d_u, d_w) = if projector_count > 0 {
            (
                Some(
                    session
                        .alloc_matrix(projector_count, max_cols, max_cols)
                        .map_err(solver_err)?,
                ),
                Some(
                    session
                        .alloc_matrix(projector_count, max_cols, max_cols)
                        .map_err(solver_err)?,
                ),
            )
        } else {
            (None, None)
        };
        let d_weights = session.alloc_f64(tile_width).map_err(solver_err)?;
        let d_delta_v = session.alloc_f64(grid_points).map_err(solver_err)?;
        Ok(Self {
            tile_width,
            grid_points,
            fft_box,
            d_u,
            d_w,
            d_weights,
            h_weights_pad: vec![0.0; tile_width],
            d_delta_v,
        })
    }
}

/// Resident GPU norm-conserving complex Bloch Hamiltonian for one k-point.
///
/// Immutable per-k basis/projector/kinetic data are staged once from
/// [`NcComplexSnapshot`]. Effective potential `V_eff(r)` is supplied in dense
/// C-order (`((ix*ny)+iy)*nz+iz`) with strictly monotonic epoch tracking.
pub struct CudaComplexHamiltonian {
    global_len: usize,
    rows: usize,
    projectors_count: usize,
    fft_shape: [usize; 3],
    grid_points: usize,
    inv_n: f64,
    cell_volume: f64,
    identity: Arc<()>,
    diagonal_static: Vec<f64>,
    d_g_to_fft: DeviceBuffer<u32>,
    d_kinetic: DeviceBuffer<f64>,
    d_beta: Option<DeviceComplexMatrix>,
    d_coupling: Option<DeviceCouplingBlocks>,
    potential_epoch: Option<u64>,
}

impl CudaComplexHamiltonian {
    pub fn from_snapshot(
        session: &mut Session,
        snap: &NcComplexSnapshot,
    ) -> Result<Self, SolverError> {
        if snap.ranks != 1 || snap.rank != 0 {
            return Err(SolverError::InvalidParameter(
                "cuda P1 complex Hamiltonian requires single rank",
            ));
        }
        let rows = snap.local_rows.len();
        let grid_points: usize = snap.fft_shape.iter().product();
        if rows != snap.local_g_to_fft_linear.len()
            || rows != snap.kinetic.len()
            || rows != snap.diagonal_static.len()
            || grid_points == 0
        {
            return Err(SolverError::InvalidParameter(
                "cuda snapshot shape mismatch",
            ));
        }
        // Validate plane_offsets bijection (even on single rank).
        let _ = validate_plane_permutation(&snap.plane_offsets, grid_points)?;

        let d_g_to_fft = session
            .upload_u32(&snap.local_g_to_fft_linear)
            .map_err(solver_err)?;
        let d_kinetic = session.upload_f64(&snap.kinetic).map_err(solver_err)?;
        let p = snap.beta.cols();
        let (d_beta, d_coupling) = if p > 0 {
            let beta = session.upload_matrix(&snap.beta, p).map_err(solver_err)?;
            let coupling = DeviceCouplingBlocks::upload(session, &snap.channels, &snap.couplings)?;
            if coupling.projector_count != p {
                return Err(SolverError::InvalidParameter("cuda beta/D width mismatch"));
            }
            (Some(beta), Some(coupling))
        } else {
            (None, None)
        };
        Ok(Self {
            global_len: snap.global_len,
            rows,
            projectors_count: p,
            fft_shape: snap.fft_shape,
            grid_points,
            inv_n: 1.0 / grid_points as f64,
            cell_volume: snap.cell_volume,
            identity: Arc::clone(&snap.identity),
            diagonal_static: snap.diagonal_static.clone(),
            d_g_to_fft,
            d_kinetic,
            d_beta,
            d_coupling,
            potential_epoch: None,
        })
    }

    pub fn global_len(&self) -> usize {
        self.global_len
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn projector_count(&self) -> usize {
        self.projectors_count
    }

    pub fn fft_shape(&self) -> [usize; 3] {
        self.fft_shape
    }

    pub fn diagonal_static(&self) -> &[f64] {
        &self.diagonal_static
    }

    pub fn identity(&self) -> &Arc<()> {
        &self.identity
    }

    pub fn potential_epoch(&self) -> Option<u64> {
        self.potential_epoch
    }

    /// Install a strictly newer potential epoch (rejects stale/replayed epochs).
    pub fn install_potential_epoch(&mut self, epoch: u64) -> Result<(), SolverError> {
        if self.potential_epoch.is_some_and(|old| epoch <= old) {
            return Err(SolverError::InvalidParameter(
                "cuda potential epoch must strictly increase",
            ));
        }
        self.potential_epoch = Some(epoch);
        Ok(())
    }

    /// Resident `H * X` over columns `x_col_offset..x_col_offset+cols` writing a
    /// complete overwrite into `out[:, out_col_offset..out_col_offset+cols]`.
    ///
    /// Computes `Y = gather(FFT(V_eff * IFFT(scatter(X)))) + T * X + beta * D * (beta^H * X)`
    /// in tiles of `scratch.tile_width`, safely handling `p == 0`, rectangular tails,
    /// and complete overwrite.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_block_resident(
        &self,
        session: &mut Session,
        veff_dense: &DeviceBuffer<f64>,
        epoch: u64,
        x: &DeviceComplexMatrix,
        x_col_offset: usize,
        cols: usize,
        out: &mut DeviceComplexMatrix,
        out_col_offset: usize,
        scratch: &mut CudaHamiltonianScratch,
    ) -> Result<(), SolverError> {
        if self.potential_epoch != Some(epoch) {
            return Err(SolverError::InvalidParameter(
                "cuda apply_block_resident: potential epoch mismatch",
            ));
        }
        if veff_dense.len() != self.grid_points
            || scratch.grid_points != self.grid_points
            || x.rows() != self.rows
            || out.rows() != self.rows
            || x_col_offset + cols > x.capacity_cols()
            || out_col_offset + cols > out.capacity_cols()
        {
            return Err(SolverError::InvalidParameter(
                "cuda apply_block_resident: invalid dimensions",
            ));
        }
        if cols == 0 {
            return Ok(());
        }

        // Local + kinetic term in tiles of `scratch.tile_width`.
        let mut done = 0usize;
        while done < cols {
            let tile = (cols - done).min(scratch.tile_width);
            let x_view = x.view_cols(x_col_offset + done, tile).map_err(solver_err)?;
            let out_view = out
                .view_cols_mut(out_col_offset + done, tile)
                .map_err(solver_err)?;
            session
                .scatter_pw_to_fft_batch(
                    x_view,
                    &self.d_g_to_fft,
                    &mut scratch.fft_box,
                    self.grid_points,
                )
                .map_err(solver_err)?;
            session
                .fft_3d_z2z_backward(self.fft_shape, tile, &mut scratch.fft_box)
                .map_err(solver_err)?;
            session
                .mul_real_potential_batch(&mut scratch.fft_box, tile, veff_dense)
                .map_err(solver_err)?;
            session
                .fft_3d_z2z_forward(self.fft_shape, tile, &mut scratch.fft_box)
                .map_err(solver_err)?;
            session
                .gather_fft_scale_add_kinetic_batch(
                    &scratch.fft_box,
                    &self.d_g_to_fft,
                    self.grid_points,
                    self.inv_n,
                    &self.d_kinetic,
                    x_view,
                    out_view,
                )
                .map_err(solver_err)?;
            done += tile;
        }

        // Nonlocal term: Y += beta * (D * (beta^H * X)); safe no-op when p == 0.
        if let (Some(beta), Some(coupling)) = (&self.d_beta, &self.d_coupling) {
            let d_u = scratch
                .d_u
                .as_mut()
                .ok_or(SolverError::InvalidParameter("cuda missing U scratch"))?;
            let d_w = scratch
                .d_w
                .as_mut()
                .ok_or(SolverError::InvalidParameter("cuda missing W scratch"))?;
            if d_u.rows() != self.projectors_count || d_w.rows() != self.projectors_count {
                return Err(SolverError::InvalidParameter(
                    "cuda U/W scratch projector row mismatch",
                ));
            }
            let x_view = x.view_cols(x_col_offset, cols).map_err(solver_err)?;
            let beta_view = beta.view();
            let u_view = d_u.view_cols_mut(0, cols).map_err(solver_err)?;
            session
                .zgemm(
                    MatrixOp::Adjoint,
                    MatrixOp::Identity,
                    Complex64::new(1.0, 0.0),
                    beta_view,
                    x_view,
                    Complex64::new(0.0, 0.0),
                    u_view,
                )
                .map_err(solver_err)?;
            let u_ro = d_u.view_cols(0, cols).map_err(solver_err)?;
            let w_view = d_w.view_cols_mut(0, cols).map_err(solver_err)?;
            session
                .apply_block_diagonal_coupling(
                    u_ro,
                    w_view,
                    &coupling.atom_offsets,
                    &coupling.atom_counts,
                    &coupling.d_offsets,
                    &coupling.d_values,
                )
                .map_err(solver_err)?;
            let w_ro = d_w.view_cols(0, cols).map_err(solver_err)?;
            let out_view = out
                .view_cols_mut(out_col_offset, cols)
                .map_err(solver_err)?;
            session
                .zgemm(
                    MatrixOp::Identity,
                    MatrixOp::Identity,
                    Complex64::new(1.0, 0.0),
                    beta_view,
                    w_ro,
                    Complex64::new(1.0, 0.0),
                    out_view,
                )
                .map_err(solver_err)?;
        }

        let out_check = out.view_cols(out_col_offset, cols).map_err(solver_err)?;
        if !session
            .check_all_finite_c64(out_check)
            .map_err(solver_err)?
        {
            return Err(SolverError::Application(
                "cuda apply_block_resident produced nonfinite values".into(),
            ));
        }
        session.record_h_apply();
        Ok(())
    }

    /// Resident `HX += (V_new - V_old) * X` for `k_kept` ΔV reuse on GPU.
    pub fn add_local_change_resident(
        &self,
        session: &mut Session,
        delta_v_dense: &DeviceBuffer<f64>,
        x: &DeviceComplexMatrix,
        cols: usize,
        hx: &mut DeviceComplexMatrix,
        scratch: &mut CudaHamiltonianScratch,
    ) -> Result<(), SolverError> {
        if delta_v_dense.len() != self.grid_points
            || x.rows() != self.rows
            || hx.rows() != self.rows
            || cols > x.cols()
            || cols > hx.cols()
        {
            return Err(SolverError::InvalidParameter(
                "cuda add_local_change_resident: invalid dimensions",
            ));
        }
        if cols == 0 {
            return Ok(());
        }
        let mut done = 0usize;
        while done < cols {
            let tile = (cols - done).min(scratch.tile_width);
            let x_view = x.view_cols(done, tile).map_err(solver_err)?;
            let hx_view = hx.view_cols_mut(done, tile).map_err(solver_err)?;
            session
                .scatter_pw_to_fft_batch(
                    x_view,
                    &self.d_g_to_fft,
                    &mut scratch.fft_box,
                    self.grid_points,
                )
                .map_err(solver_err)?;
            session
                .fft_3d_z2z_backward(self.fft_shape, tile, &mut scratch.fft_box)
                .map_err(solver_err)?;
            session
                .mul_real_potential_batch(&mut scratch.fft_box, tile, delta_v_dense)
                .map_err(solver_err)?;
            session
                .fft_3d_z2z_forward(self.fft_shape, tile, &mut scratch.fft_box)
                .map_err(solver_err)?;
            session
                .gather_fft_scale_axpy_batch(
                    &scratch.fft_box,
                    &self.d_g_to_fft,
                    self.grid_points,
                    self.inv_n,
                    hx_view,
                )
                .map_err(solver_err)?;
            done += tile;
        }
        let hx_check = hx.view_cols(0, cols).map_err(solver_err)?;
        if !session.check_all_finite_c64(hx_check).map_err(solver_err)? {
            return Err(SolverError::Application(
                "cuda add_local_change_resident produced nonfinite values".into(),
            ));
        }
        Ok(())
    }

    /// Accumulate `rho_dense[r] += sum_j weights[j] * |u_j(r)|^2 / Omega` in
    /// strictly ascending band order across tiles. Caller zeroes `rho_dense`
    /// once before summing over k-points.
    pub fn accumulate_density_resident(
        &self,
        session: &mut Session,
        x: &DeviceComplexMatrix,
        weights: &[f64],
        rho_dense: &mut DeviceBuffer<f64>,
        scratch: &mut CudaHamiltonianScratch,
    ) -> Result<(), SolverError> {
        let n_bands = weights.len();
        if x.rows() != self.rows
            || n_bands > x.cols()
            || rho_dense.len() != self.grid_points
            || weights.iter().any(|w| !w.is_finite() || *w < 0.0)
        {
            return Err(SolverError::InvalidParameter(
                "cuda accumulate_density_resident: invalid inputs",
            ));
        }
        if n_bands == 0 {
            return Ok(());
        }
        let mut done = 0usize;
        while done < n_bands {
            let tile = (n_bands - done).min(scratch.tile_width);
            let x_view = x.view_cols(done, tile).map_err(solver_err)?;
            scratch.h_weights_pad.fill(0.0);
            scratch.h_weights_pad[..tile].copy_from_slice(&weights[done..done + tile]);
            session
                .write_f64(&mut scratch.d_weights, &scratch.h_weights_pad)
                .map_err(solver_err)?;
            session
                .scatter_pw_to_fft_batch(
                    x_view,
                    &self.d_g_to_fft,
                    &mut scratch.fft_box,
                    self.grid_points,
                )
                .map_err(solver_err)?;
            session
                .fft_3d_z2z_backward(self.fft_shape, tile, &mut scratch.fft_box)
                .map_err(solver_err)?;
            session
                .accumulate_density_tile(
                    &scratch.fft_box,
                    &scratch.d_weights,
                    tile,
                    self.cell_volume,
                    rho_dense,
                )
                .map_err(solver_err)?;
            done += tile;
        }
        session.record_density_call();
        Ok(())
    }

    /// Compute per-band weighted kinetic energy and total weighted nonlocal
    /// energy on GPU for the leading `weights.len()` columns of `x`.
    pub fn band_kinetic_and_nonlocal_resident(
        &self,
        session: &mut Session,
        x: &DeviceComplexMatrix,
        weights: &[f64],
        scratch: &mut CudaHamiltonianScratch,
    ) -> Result<(Vec<f64>, f64), SolverError> {
        let bands = weights.len();
        if x.rows() != self.rows || bands > x.cols() {
            return Err(SolverError::InvalidParameter(
                "cuda band_kinetic_and_nonlocal_resident: shape mismatch",
            ));
        }
        let x_view = x.view_cols(0, bands).map_err(solver_err)?;
        let raw_kin = session
            .weighted_diag_expectation(x_view, &self.d_kinetic)
            .map_err(solver_err)?;
        let kinetic: Vec<f64> = raw_kin
            .into_iter()
            .zip(weights)
            .map(|(k, &w)| w * k)
            .collect();
        let nonlocal = if let (Some(beta), Some(coupling)) = (&self.d_beta, &self.d_coupling) {
            let d_u = scratch
                .d_u
                .as_mut()
                .ok_or(SolverError::InvalidParameter("cuda missing U scratch"))?;
            let d_w = scratch
                .d_w
                .as_mut()
                .ok_or(SolverError::InvalidParameter("cuda missing W scratch"))?;
            let beta_view = beta.view();
            let u_view = d_u.view_cols_mut(0, bands).map_err(solver_err)?;
            session
                .zgemm(
                    MatrixOp::Adjoint,
                    MatrixOp::Identity,
                    Complex64::new(1.0, 0.0),
                    beta_view,
                    x_view,
                    Complex64::new(0.0, 0.0),
                    u_view,
                )
                .map_err(solver_err)?;
            let u_ro = d_u.view_cols(0, bands).map_err(solver_err)?;
            let w_view = d_w.view_cols_mut(0, bands).map_err(solver_err)?;
            session
                .apply_block_diagonal_coupling(
                    u_ro,
                    w_view,
                    &coupling.atom_offsets,
                    &coupling.atom_counts,
                    &coupling.d_offsets,
                    &coupling.d_values,
                )
                .map_err(solver_err)?;
            let w_ro = d_w.view_cols(0, bands).map_err(solver_err)?;
            let nl_per_band = session
                .col_real_inner_product(u_ro, w_ro)
                .map_err(solver_err)?;
            nl_per_band
                .into_iter()
                .zip(weights)
                .map(|(e, &w)| e * w)
                .sum()
        } else {
            0.0
        };
        Ok((kinetic, nonlocal))
    }
}

/// Output of one resident GPU spectral Hartree + hybrid host-XC PBE evaluation.
pub struct CudaPbeFieldOut {
    pub hartree_ha: f64,
    pub xc_ha: f64,
    pub xc_integral_ha: f64,
    pub core_electrons: Option<f64>,
    pub core_potential_integral_ha: Option<f64>,
    pub v0_ha: f64,
    /// `V_H + V_xc` in the caller's field plane layout.
    pub hxc_planes: Vec<f64>,
    /// `V_H` in the caller's field plane layout.
    pub vh_planes: Vec<f64>,
}

/// Resident GPU spectral Hartree + hybrid PBE evaluator.
///
/// Keeps valence/total FFTs, Hartree Coulomb solve, NLCC core addition,
/// Nyquist-zeroed Cartesian gradients, `sigma`, flux divergence, `V_xc`,
/// `V_eff`, and field integrals resident on GPU, while transferring ONE
/// contiguous `(rho_eff, sigma)` batch to the exact host `xcx` + PW92
/// evaluator (`evaluate_pbe_pointwise_unpolarized`) per field evaluation.
pub struct CudaPbeFields {
    dims: [usize; 3],
    grid_points: usize,
    inv_n: f64,
    dv: f64,
    prefactor: Pw92Prefactor,
    d_plane_offsets: Option<DeviceBuffer<u32>>,
    d_coulomb: DeviceBuffer<f64>,
    d_grad_mult: DeviceBuffer<f64>,
    d_v_ion_dense: DeviceBuffer<f64>,
    d_core_dense: Option<DeviceBuffer<f64>>,
    d_core_g: Option<DeviceBuffer<Complex64>>,
    core_electrons: Option<f64>,
    // Preallocated scratch buffers (no per-map allocations)
    d_plane_tmp: DeviceBuffer<f64>,
    d_val_r: DeviceBuffer<f64>,
    d_total_r: DeviceBuffer<f64>,
    d_val_g: DeviceBuffer<Complex64>,
    d_total_g: DeviceBuffer<Complex64>,
    d_box1: DeviceBuffer<Complex64>,
    d_grad_r: DeviceBuffer<Complex64>,
    d_flux_box: DeviceBuffer<Complex64>,
    d_rho_eff: DeviceBuffer<f64>,
    d_sigma: DeviceBuffer<f64>,
    d_vrho: DeviceBuffer<f64>,
    d_flux_factor: DeviceBuffer<f64>,
    d_vh: DeviceBuffer<f64>,
    d_vxc: DeviceBuffer<f64>,
    d_hxc: DeviceBuffer<f64>,
    d_veff: DeviceBuffer<f64>,
    // Reusable host staging buffers for the single contiguous pointwise XC call
    h_rho_eff: Vec<f64>,
    h_sigma: Vec<f64>,
}

impl CudaPbeFields {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        session: &mut Session,
        dims: [usize; 3],
        cell: &Cell,
        plane_offsets: &[usize],
        ionic_planes: &[f64],
        core_planes: Option<&[f64]>,
        prefactor: Pw92Prefactor,
    ) -> Result<Self, PhysicsError> {
        let grid_points: usize = dims.iter().product();
        if grid_points == 0 || ionic_planes.len() != grid_points {
            return Err(PhysicsError::Shape);
        }
        let inv_n = 1.0 / grid_points as f64;
        let dv = cell.volume_bohr3() * inv_n;
        let perm = validate_plane_permutation(plane_offsets, grid_points)
            .map_err(|e| PhysicsError::Xc(e.to_string()))?;
        let d_plane_offsets = perm
            .as_deref()
            .map(|p| session.upload_u32(p))
            .transpose()
            .map_err(physics_err)?;

        let coulomb = coulomb_multiplier_grid(dims, cell);
        let grad_mult = grad_multiplier_grids(dims, cell);
        let d_coulomb = session.upload_f64(&coulomb).map_err(physics_err)?;
        let d_grad_mult = session.upload_f64(&grad_mult).map_err(physics_err)?;

        let mut d_plane_tmp = session.alloc_f64(grid_points).map_err(physics_err)?;
        let mut d_v_ion_dense = session.alloc_f64(grid_points).map_err(physics_err)?;
        if let Some(offsets) = &d_plane_offsets {
            session
                .write_f64(&mut d_plane_tmp, ionic_planes)
                .map_err(physics_err)?;
            session
                .permute_f64_scatter(&d_plane_tmp, &mut d_v_ion_dense, offsets)
                .map_err(physics_err)?;
        } else {
            session
                .write_f64(&mut d_v_ion_dense, ionic_planes)
                .map_err(physics_err)?;
        }

        let (d_core_dense, d_core_g, core_electrons) = if let Some(core) = core_planes {
            if core.len() != grid_points {
                return Err(PhysicsError::Shape);
            }
            let mut core_d = session.alloc_f64(grid_points).map_err(physics_err)?;
            if let Some(offsets) = &d_plane_offsets {
                session
                    .write_f64(&mut d_plane_tmp, core)
                    .map_err(physics_err)?;
                session
                    .permute_f64_scatter(&d_plane_tmp, &mut core_d, offsets)
                    .map_err(physics_err)?;
            } else {
                session.write_f64(&mut core_d, core).map_err(physics_err)?;
            }
            let mut core_g = session.alloc_c64(grid_points).map_err(physics_err)?;
            session
                .real_to_complex(&core_d, &mut core_g)
                .map_err(physics_err)?;
            session
                .fft_3d_z2z_forward(dims, 1, &mut core_g)
                .map_err(physics_err)?;
            session
                .scale_c64(&mut core_g, grid_points, inv_n)
                .map_err(physics_err)?;
            let ne_core = dv * session.sum_f64(&core_d).map_err(physics_err)?;
            (Some(core_d), Some(core_g), Some(ne_core))
        } else {
            (None, None, None)
        };

        Ok(Self {
            dims,
            grid_points,
            inv_n,
            dv,
            prefactor,
            d_plane_offsets,
            d_coulomb,
            d_grad_mult,
            d_v_ion_dense,
            d_core_dense,
            d_core_g,
            core_electrons,
            d_plane_tmp,
            d_val_r: session.alloc_f64(grid_points).map_err(physics_err)?,
            d_total_r: session.alloc_f64(grid_points).map_err(physics_err)?,
            d_val_g: session.alloc_c64(grid_points).map_err(physics_err)?,
            d_total_g: session.alloc_c64(grid_points).map_err(physics_err)?,
            d_box1: session.alloc_c64(grid_points).map_err(physics_err)?,
            d_grad_r: session.alloc_c64(3 * grid_points).map_err(physics_err)?,
            d_flux_box: session.alloc_c64(3 * grid_points).map_err(physics_err)?,
            d_rho_eff: session.alloc_f64(grid_points).map_err(physics_err)?,
            d_sigma: session.alloc_f64(grid_points).map_err(physics_err)?,
            d_vrho: session.alloc_f64(grid_points).map_err(physics_err)?,
            d_flux_factor: session.alloc_f64(grid_points).map_err(physics_err)?,
            d_vh: session.alloc_f64(grid_points).map_err(physics_err)?,
            d_vxc: session.alloc_f64(grid_points).map_err(physics_err)?,
            d_hxc: session.alloc_f64(grid_points).map_err(physics_err)?,
            d_veff: session.alloc_f64(grid_points).map_err(physics_err)?,
            h_rho_eff: vec![0.0; grid_points],
            h_sigma: vec![0.0; grid_points],
        })
    }

    /// Borrow the resident dense C-order effective potential `V_eff(r)` on GPU.
    pub fn veff_dense(&self) -> &DeviceBuffer<f64> {
        &self.d_veff
    }

    /// Upload a cached `hxc` plane field back into `d_veff = V_ion + hxc` on GPU
    /// (used when `field_cache` hits an already-computed `hxc` from a prior map).
    pub fn install_cached_hxc_planes(
        &mut self,
        session: &mut Session,
        hxc_planes: &[f64],
    ) -> Result<f64, PhysicsError> {
        if hxc_planes.len() != self.grid_points {
            return Err(PhysicsError::Shape);
        }
        if let Some(offsets) = &self.d_plane_offsets {
            session
                .write_f64(&mut self.d_plane_tmp, hxc_planes)
                .map_err(physics_err)?;
            session
                .permute_f64_scatter(&self.d_plane_tmp, &mut self.d_hxc, offsets)
                .map_err(physics_err)?;
        } else {
            session
                .write_f64(&mut self.d_hxc, hxc_planes)
                .map_err(physics_err)?;
        }
        session
            .add_f64(&self.d_v_ion_dense, &self.d_hxc, &mut self.d_veff)
            .map_err(physics_err)?;
        let v0 = session.sum_f64(&self.d_veff).map_err(physics_err)? * self.inv_n;
        Ok(v0)
    }

    /// Permute a dense C-order density buffer on GPU back to caller plane order
    /// and download to host (one `N`-f64 transfer per SCF map).
    pub fn download_density_planes(
        &mut self,
        session: &mut Session,
        rho_dense: &DeviceBuffer<f64>,
    ) -> Result<Vec<f64>, PhysicsError> {
        let mut out = vec![0.0; self.grid_points];
        if let Some(offsets) = &self.d_plane_offsets {
            session
                .permute_f64_gather(rho_dense, &mut self.d_plane_tmp, offsets)
                .map_err(physics_err)?;
            session
                .download_f64_into(&self.d_plane_tmp, &mut out)
                .map_err(physics_err)?;
        } else {
            session
                .download_f64_into(rho_dense, &mut out)
                .map_err(physics_err)?;
        }
        Ok(out)
    }

    /// Evaluate Hartree + PBE fields on GPU (with ONE contiguous host `xcx` +
    /// PW92 batch) for valence density `val_planes` in caller plane layout.
    pub fn evaluate(
        &mut self,
        session: &mut Session,
        val_planes: &[f64],
        screening: bool,
    ) -> Result<CudaPbeFieldOut, PhysicsError> {
        if val_planes.len() != self.grid_points {
            return Err(PhysicsError::Shape);
        }
        // 1. Upload valence density and permute to dense C-order.
        if let Some(offsets) = &self.d_plane_offsets {
            session
                .write_f64(&mut self.d_plane_tmp, val_planes)
                .map_err(physics_err)?;
            session
                .permute_f64_scatter(&self.d_plane_tmp, &mut self.d_val_r, offsets)
                .map_err(physics_err)?;
        } else {
            session
                .write_f64(&mut self.d_val_r, val_planes)
                .map_err(physics_err)?;
        }

        // 2. Total density for XC (valence + NLCC core when present).
        let has_core = if let Some(core) = &self.d_core_dense {
            session
                .add_f64(&self.d_val_r, core, &mut self.d_total_r)
                .map_err(physics_err)?;
            true
        } else {
            false
        };
        let total_r = if has_core {
            &self.d_total_r
        } else {
            &self.d_val_r
        };

        // 3. GPU valence forward FFT (normalized by 1/N once).
        session
            .real_to_complex(&self.d_val_r, &mut self.d_val_g)
            .map_err(physics_err)?;
        session
            .fft_3d_z2z_forward(self.dims, 1, &mut self.d_val_g)
            .map_err(physics_err)?;
        session
            .scale_c64(&mut self.d_val_g, self.grid_points, self.inv_n)
            .map_err(physics_err)?;

        // 4. GPU Hartree potential: 4*pi / |G|^2 with G = 0 zeroed.
        session
            .apply_coulomb_g(&self.d_val_g, &self.d_coulomb, &mut self.d_box1)
            .map_err(physics_err)?;
        session
            .fft_3d_z2z_backward(self.dims, 1, &mut self.d_box1)
            .map_err(physics_err)?;
        let vh_im_max = session
            .complex_to_real_f64(&self.d_box1, &mut self.d_vh)
            .map_err(physics_err)?;
        if !vh_im_max.is_finite() {
            return Err(PhysicsError::Unrepresentable);
        }
        let hartree_ha = 0.5
            * self.dv
            * session
                .dot_f64(&self.d_val_r, &self.d_vh)
                .map_err(physics_err)?;

        // 5. GPU total-density G coefficients for PBE gradients (matching CPU
        //    screened_argument projection when screening is active and any point
        //    is <= DENSITY_THRESHOLD).
        let screened_count = if screening {
            session
                .screen_density_r(total_r, DENSITY_THRESHOLD, &mut self.d_total_g)
                .map_err(physics_err)?
        } else {
            0
        };
        let use_total_g = if screening && screened_count > 0 {
            session
                .fft_3d_z2z_forward(self.dims, 1, &mut self.d_total_g)
                .map_err(physics_err)?;
            session
                .scale_c64(&mut self.d_total_g, self.grid_points, self.inv_n)
                .map_err(physics_err)?;
            true
        } else if let Some(core_g) = &self.d_core_g {
            session
                .add_c64(&self.d_val_g, core_g, &mut self.d_total_g)
                .map_err(physics_err)?;
            true
        } else {
            false
        };
        let grad_src_g = if use_total_g {
            &self.d_total_g
        } else {
            &self.d_val_g
        };

        // 6. Three Nyquist-zeroed Cartesian gradients via one batched 3D IFFT.
        session
            .apply_grad_multipliers_batch3(grad_src_g, &self.d_grad_mult, &mut self.d_grad_r)
            .map_err(physics_err)?;
        session
            .fft_3d_z2z_backward(self.dims, 3, &mut self.d_grad_r)
            .map_err(physics_err)?;
        session
            .form_rho_sigma(
                total_r,
                &self.d_grad_r,
                DENSITY_THRESHOLD,
                &mut self.d_rho_eff,
                &mut self.d_sigma,
            )
            .map_err(physics_err)?;

        // 7. Download ONE contiguous (rho_eff, sigma) batch -> exact host xcx/PW92.
        session
            .download_f64_into(&self.d_rho_eff, &mut self.h_rho_eff)
            .map_err(physics_err)?;
        session
            .download_f64_into(&self.d_sigma, &mut self.h_sigma)
            .map_err(physics_err)?;
        let PointwisePbeOut {
            vrho,
            flux_factor,
            energy: xc_ha,
        } = evaluate_pbe_pointwise_unpolarized(
            self.prefactor,
            &self.h_rho_eff,
            &self.h_rho_eff,
            &self.h_sigma,
            self.dv,
            false,
        )?;
        session
            .write_f64(&mut self.d_vrho, &vrho)
            .map_err(physics_err)?;
        session
            .write_f64(&mut self.d_flux_factor, &flux_factor)
            .map_err(physics_err)?;

        // 8. GPU flux divergence -> V_xc = vrho - div(flux), Hxc = V_H + V_xc, V_eff = V_ion + Hxc.
        session
            .form_fluxes_batch3(&self.d_grad_r, &self.d_flux_factor, &mut self.d_flux_box)
            .map_err(physics_err)?;
        session
            .fft_3d_z2z_forward(self.dims, 3, &mut self.d_flux_box)
            .map_err(physics_err)?;
        session
            .accumulate_divergence_g(
                &self.d_flux_box,
                &self.d_grad_mult,
                self.inv_n,
                &mut self.d_box1,
            )
            .map_err(physics_err)?;
        session
            .fft_3d_z2z_backward(self.dims, 1, &mut self.d_box1)
            .map_err(physics_err)?;
        session
            .finalize_pbe_potentials(
                &self.d_vrho,
                &self.d_box1,
                &self.d_vh,
                &self.d_v_ion_dense,
                total_r,
                DENSITY_THRESHOLD,
                screening,
                &mut self.d_vxc,
                &mut self.d_hxc,
                &mut self.d_veff,
            )
            .map_err(physics_err)?;

        if !session
            .check_all_finite_f64(&self.d_vxc)
            .map_err(physics_err)?
            || !session
                .check_all_finite_f64(&self.d_veff)
                .map_err(physics_err)?
        {
            return Err(PhysicsError::Unrepresentable);
        }

        // 9. GPU field integrals (valence-only Hartree & V_xc contractions + NLCC core integral).
        let xc_integral_ha = self.dv
            * session
                .dot_f64(&self.d_val_r, &self.d_vxc)
                .map_err(physics_err)?;
        let v0_ha = session.sum_f64(&self.d_veff).map_err(physics_err)? * self.inv_n;
        let core_potential_integral_ha = if let Some(core) = &self.d_core_dense {
            Some(self.dv * session.dot_f64(core, &self.d_vxc).map_err(physics_err)?)
        } else {
            None
        };

        // 10. Download hxc and vh in caller plane layout for CPU audit/double-counting.
        let mut hxc_planes = vec![0.0; self.grid_points];
        let mut vh_planes = vec![0.0; self.grid_points];
        if let Some(offsets) = &self.d_plane_offsets {
            session
                .permute_f64_gather(&self.d_hxc, &mut self.d_plane_tmp, offsets)
                .map_err(physics_err)?;
            session
                .download_f64_into(&self.d_plane_tmp, &mut hxc_planes)
                .map_err(physics_err)?;
            session
                .permute_f64_gather(&self.d_vh, &mut self.d_plane_tmp, offsets)
                .map_err(physics_err)?;
            session
                .download_f64_into(&self.d_plane_tmp, &mut vh_planes)
                .map_err(physics_err)?;
        } else {
            session
                .download_f64_into(&self.d_hxc, &mut hxc_planes)
                .map_err(physics_err)?;
            session
                .download_f64_into(&self.d_vh, &mut vh_planes)
                .map_err(physics_err)?;
        }

        if !hartree_ha.is_finite()
            || !xc_ha.is_finite()
            || !xc_integral_ha.is_finite()
            || !v0_ha.is_finite()
        {
            return Err(PhysicsError::Unrepresentable);
        }

        session.record_pbe_spectral_call();
        Ok(CudaPbeFieldOut {
            hartree_ha,
            xc_ha,
            xc_integral_ha,
            core_electrons: self.core_electrons,
            core_potential_integral_ha,
            v0_ha,
            hxc_planes,
            vh_planes,
        })
    }
}
