//! Resident CUDA P1 execution backend lifecycle, P1 scope validation, and
//! provenance/counter reporting for the complex norm-conserving PBE SCF route.
//!
//! No raw CUDA pointers live here. On non-CUDA builds, requesting
//! [`ExecutionBackend::Cuda`] fails closed with an explicit typed error before
//! any allocation or SCF work begins (zero silent CPU fallback).

#[cfg(feature = "cuda")]
use crate::{
    Functional,
    model::{GammaReal, Verification},
};
use crate::{model::ScfError, refstart::StartInput};
use dft_geometry::kpoints::KPoint;

/// Explicit execution backend for a reference SCF run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExecutionBackend {
    #[default]
    Cpu,
    Cuda {
        device: u32,
    },
}

impl ExecutionBackend {
    pub fn is_cuda(self) -> bool {
        matches!(self, Self::Cuda { .. })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda { .. } => "cuda",
        }
    }

    pub fn gpu_device(self) -> Option<u32> {
        match self {
            Self::Cpu => None,
            Self::Cuda { device } => Some(device),
        }
    }
}

/// Complete GPU provenance and counter report recorded in `results.json`
/// under `execution.gpu` and `reference_scf.gpu`.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuRunReport {
    pub requested_backend: String,
    pub actual_backend: String,
    pub device_name: String,
    pub device_uuid: String,
    pub gpu_device: u32,
    pub driver_version: String,
    pub toolkit_version: String,
    pub kernel_manifest_sha256: String,
    pub memory_budget_bytes: u64,
    pub peak_device_bytes: u64,
    pub h2d_bytes: u64,
    pub h2d_calls: u64,
    pub d2h_bytes: u64,
    pub d2h_calls: u64,
    pub fft_calls: u64,
    pub h_apply_calls: u64,
    pub gemm_calls: u64,
    pub density_calls: u64,
    pub pbe_spectral_calls: u64,
    pub primary_solves: u64,
    pub redo_solves: u64,
    pub verification_solves: u64,
    pub tile_width: usize,
    pub kernel_launches: u64,
    pub gpu_elapsed_ms: f64,
    pub cold_init_ms: f64,
    pub plan_build_ms: f64,
    pub kept_hx_hits: u64,
    pub kept_hx_invalidations: u64,
}

/// Engine-level defense-in-depth validation of the exact P1 CUDA allowlist
/// (BAANDI-GPU-DESIGN Section 3). Runs before any device probe, allocation,
/// or SCF map.
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_p1_cuda_scope(
    input: &StartInput<'_>,
    points: &[KPoint],
    ranks: usize,
    has_symmetry: bool,
    has_policy: bool,
    has_seed: bool,
    has_derivatives: bool,
    save_ionic_seed: bool,
) -> Result<(), ScfError> {
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            input,
            points,
            ranks,
            has_symmetry,
            has_policy,
            has_seed,
            has_derivatives,
            save_ionic_seed,
        );
        Err(ScfError::InvalidInput(
            "CUDA backend requested, but this binary was built without the `cuda` feature; rebuild with `--features cuda` or select `[performance] backend = \"cpu\"`",
        ))
    }

    #[cfg(feature = "cuda")]
    {
        let o = input.options;
        if ranks != 1 {
            return Err(ScfError::InvalidInput(
                "CUDA P1 requires a single MPI process (ranks == 1); distributed GPU execution is deferred to X1/X2",
            ));
        }
        if o.mixed_basis.is_some() {
            return Err(ScfError::InvalidInput(
                "CUDA P1 supports pure plane-wave calculations only; [mixed_basis] is unsupported",
            ));
        }
        if has_policy {
            return Err(ScfError::InvalidInput(
                "CUDA P1 supports nonmagnetic fixed-occupation SCF only; spin-polarized and Fermi-Dirac runs are unsupported",
            ));
        }
        if has_seed {
            return Err(ScfError::InvalidInput(
                "CUDA P1 requires a cold start; seeded/restarted runs are unsupported",
            ));
        }
        if has_symmetry {
            return Err(ScfError::InvalidInput(
                "CUDA P1 requires symmetry.mode = \"off\"",
            ));
        }
        if has_derivatives || save_ionic_seed {
            return Err(ScfError::InvalidInput(
                "CUDA P1 supports ground-state SCF only; forces, stress, relaxation, MD, and ionic seed export are unsupported",
            ));
        }
        if o.functional != Functional::Pbe {
            return Err(ScfError::InvalidInput(
                "CUDA P1 supports PBE only (xc.functional = \"pbe\")",
            ));
        }
        if o.verification != Verification::FixedPoint {
            return Err(ScfError::InvalidInput(
                "CUDA P1 requires fixed-point verification enabled (scf.verify = \"fixed_point\")",
            ));
        }
        if o.standard.is_none() {
            return Err(ScfError::InvalidInput(
                "CUDA P1 requires the production reference SCF driver (standard profile)",
            ));
        }
        if o.dual_grid_active() {
            return Err(ScfError::InvalidInput(
                "CUDA P1 requires a single density grid (dual grid ecutrho_ry > 4*ecutwfc_ry / smooth_fft_grid is unsupported)",
            ));
        }
        if o.solvation.is_some() {
            return Err(ScfError::InvalidInput(
                "CUDA P1 does not support [solvation]",
            ));
        }
        if o.embedding.is_some() {
            return Err(ScfError::InvalidInput(
                "CUDA P1 does not support [embedding]",
            ));
        }
        if o.hubbard.is_some() || o.starting_magnetization.is_some() {
            return Err(ScfError::InvalidInput(
                "CUDA P1 does not support [hubbard] or starting_magnetization",
            ));
        }
        if crate::refscf::uspp::active(input.potentials)? {
            return Err(ScfError::InvalidInput(
                "CUDA P1 supports norm-conserving UPF v2 pseudopotentials only; USPP and PAW are unsupported",
            ));
        }
        let is_single_gamma = points.len() == 1 && points[0].fractional == [0.0; 3];
        if is_single_gamma && o.gamma_real == GammaReal::On {
            return Err(ScfError::InvalidInput(
                "CUDA P1 supports the complex Bloch route only; set [scf] gamma_real = \"off\" for Gamma-point runs (real Gamma is deferred to P2)",
            ));
        }
        let cfg = dft_numerics::switches::RunConfig::current();
        if cfg.on(dft_numerics::switches::Id::REFSCF_RMM) {
            return Err(ScfError::InvalidInput(
                "CUDA P1 requires standard Davidson; REFSCF_RMM is unsupported",
            ));
        }
        if cfg.on(dft_numerics::switches::Id::REFSCF_LADDER) {
            return Err(ScfError::InvalidInput(
                "CUDA P1 requires cold final-cutoff start; REFSCF_LADDER is unsupported",
            ));
        }
        if !cfg.on(dft_numerics::switches::Id::XC_SCREEN_NEGATIVE)
            || cfg.choice(dft_numerics::switches::Id::XC_NEGATIVE) != "screen"
            || cfg
                .number(dft_numerics::switches::Id::XC_GGA_SCREEN)
                .is_some_and(|v| v > 0.0)
        {
            return Err(ScfError::InvalidInput(
                "CUDA P1 requires normal negative-density screening (xc_screen_negative = \"on\", xc_negative = \"screen\", xc_gga_screen = 0)",
            ));
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
pub(in crate::refscf) mod resident {
    use super::GpuRunReport;
    use crate::{
        energy::CoreXcLedger,
        model::ScfError,
        refscf::{
            k_map,
            map::Fields,
            numerical,
            record::{CorrectionRecord, SolveRecord},
        },
        refstart::{KOrbitals, KStartState},
    };
    use dft_geometry::Cell;
    use dft_mpi::Collective;
    use dft_numerics::{
        cuda_backend::{BackendError, DeviceBuffer, DeviceComplexMatrix, Session},
        linalg::ComplexMatrix,
    };
    use dft_physics::{
        cuda_complex::{CudaComplexHamiltonian, CudaHamiltonianScratch, CudaPbeFields},
        distributed_complex::NcComplexSnapshot,
    };
    use dft_solvers::{
        SolverError, ref_davidson,
        ref_davidson_complex::{
            ResidentComplexOperator, ResidentSolution, ResidentWorkspace, resident_capacity,
            solve_resident,
        },
    };
    use std::{collections::BTreeMap, sync::Arc, time::Instant};

    fn cuda_err(e: BackendError) -> ScfError {
        ScfError::Numerical(format!("CUDA execution failure: {e}"))
    }

    struct KeptMeta {
        identity: Arc<()>,
        epoch: u64,
        orbital_version: u64,
    }

    struct ResidentKState {
        op: CudaComplexHamiltonian,
        d_orbitals: DeviceComplexMatrix,
        d_out_x: DeviceComplexMatrix,
        d_out_hx: DeviceComplexMatrix,
        d_retry_x: DeviceComplexMatrix,
        d_kept_hx: DeviceComplexMatrix,
        d_kept_work_hx: DeviceComplexMatrix,
        d_kept_veff: DeviceBuffer<f64>,
        kept_meta: Option<KeptMeta>,
        orbital_version: u64,
        out_orbital_version: u64,
    }

    /// Single-rank, single-stream resident GPU execution context for one SCF run.
    pub(crate) struct ResidentRun {
        session: Session,
        gpu_device: u32,
        tile_width: usize,
        bands: usize,
        pbe: CudaPbeFields,
        scratch: CudaHamiltonianScratch,
        d_rho_dense: DeviceBuffer<f64>,
        d_delta_v: DeviceBuffer<f64>,
        d_zero_f64: DeviceBuffer<f64>,
        workspaces: BTreeMap<usize, ResidentWorkspace>,
        k_states: Vec<ResidentKState>,
        current_epoch: u64,
        current_v0: f64,
        cached_veff_density_key: Option<Vec<f64>>,
        primary_solves: u64,
        redo_solves: u64,
        verification_solves: u64,
        kept_hx_hits: u64,
        kept_hx_invalidations: u64,
        kept_preserve: bool,
        next_version: u64,
    }

    /// Borrow-splitting adapter implementing [`ResidentComplexOperator`] for
    /// one k-point inside `solve_resident`.
    struct ResidentOpAdapter<'a> {
        session: &'a mut Session,
        op: &'a CudaComplexHamiltonian,
        veff_dense: &'a DeviceBuffer<f64>,
        epoch: u64,
        scratch: &'a mut CudaHamiltonianScratch,
    }

    impl ResidentComplexOperator for ResidentOpAdapter<'_> {
        fn global_len(&self) -> usize {
            self.op.global_len()
        }

        fn local_rows_len(&self) -> usize {
            self.op.rows()
        }

        fn session_mut(&mut self) -> &mut Session {
            self.session
        }

        fn apply_block_resident(
            &mut self,
            x: &DeviceComplexMatrix,
            x_col_offset: usize,
            cols: usize,
            out: &mut DeviceComplexMatrix,
            out_col_offset: usize,
        ) -> Result<(), SolverError> {
            self.op.apply_block_resident(
                self.session,
                self.veff_dense,
                self.epoch,
                x,
                x_col_offset,
                cols,
                out,
                out_col_offset,
                self.scratch,
            )
        }
    }

    /// Pre-launch checked memory estimate for a candidate FFT tile width `tile`.
    fn estimate_run_bytes(
        snapshots: &[NcComplexSnapshot],
        bands: usize,
        grid_points: usize,
        tile: usize,
        fft_ws_bytes: u64,
        reserve_bytes: u64,
    ) -> Result<u64, ScfError> {
        let ovf = || ScfError::Numerical("CUDA pre-launch memory budget overflow".into());
        let mut total: u64 = 0;
        let mut unique_rows_cap: BTreeMap<usize, usize> = BTreeMap::new();
        let mut max_p = 0usize;
        let mut max_cap = bands;
        for snap in snapshots {
            let g = snap.local_rows.len();
            let p = snap.beta.cols();
            let cap = resident_capacity(snap.global_len, bands, 0);
            max_p = max_p.max(p);
            max_cap = max_cap.max(cap);
            unique_rows_cap
                .entry(g)
                .and_modify(|c| *c = (*c).max(cap))
                .or_insert(cap);
            let couplings: usize = snap.couplings.iter().map(Vec::len).sum();
            // beta (g*p*16) + 6 orbital/hx buffers (6*g*b*16) + kinetic (g*8)
            // + g_to_fft (g*4) + coupling + kept_veff (N*8)
            let k_bytes = 16u64
                .checked_mul(
                    (g as u64)
                        .checked_mul(
                            (p as u64)
                                .checked_add(6u64.checked_mul(bands as u64).ok_or_else(ovf)?)
                                .ok_or_else(ovf)?,
                        )
                        .ok_or_else(ovf)?,
                )
                .and_then(|x| x.checked_add(12u64.checked_mul(g as u64)?))
                .and_then(|x| x.checked_add(8u64.checked_mul(couplings as u64)?))
                .and_then(|x| x.checked_add(8u64.checked_mul(grid_points as u64)?))
                .ok_or_else(ovf)?;
            total = total.checked_add(k_bytes).ok_or_else(ovf)?;
        }
        // Davidson resident workspaces per unique g
        for (&g, &cap) in &unique_rows_cap {
            let panels = 16u64
                .checked_mul(g as u64)
                .and_then(|x| {
                    x.checked_mul(
                        6u64.checked_mul(cap as u64)?
                            .checked_add(3u64.checked_mul(bands as u64)?)?,
                    )
                })
                .ok_or_else(ovf)?;
            let mut small = 0u64;
            for r in bands..=cap {
                let term = 32u64
                    .checked_mul(r as u64)
                    .and_then(|v| v.checked_mul(cap as u64))
                    .ok_or_else(ovf)?;
                small = small.checked_add(term).ok_or_else(ovf)?;
            }
            let diag = 8u64.checked_mul(g as u64).ok_or_else(ovf)?;
            total = total
                .checked_add(panels)
                .and_then(|x| x.checked_add(small))
                .and_then(|x| x.checked_add(diag))
                .ok_or_else(ovf)?;
        }
        // Shared Hamiltonian scratch: fft_box (N*tile*16) + U,W (2*p*max_cap*16) + weights + delta_v
        let scratch_bytes = 16u64
            .checked_mul(
                (grid_points as u64)
                    .checked_mul(tile as u64)
                    .and_then(|x| {
                        x.checked_add(
                            2u64.checked_mul(max_p as u64)?
                                .checked_mul(max_cap as u64)?,
                        )
                    })
                    .ok_or_else(ovf)?,
            )
            .and_then(|x| {
                x.checked_add(8u64.checked_mul((grid_points as u64).checked_add(tile as u64)?)?)
            })
            .ok_or_else(ovf)?;
        // PBE spectral fields (~10 complex grids + ~18 real grids + plane_offsets)
        let pbe_bytes = (16u64 * 10 + 8u64 * 18 + 4u64)
            .checked_mul(grid_points as u64)
            .ok_or_else(ovf)?;
        total
            .checked_add(scratch_bytes)
            .and_then(|x| x.checked_add(pbe_bytes))
            .and_then(|x| x.checked_add(fft_ws_bytes))
            .and_then(|x| x.checked_add(reserve_bytes))
            .ok_or_else(ovf)
    }

    impl ResidentRun {
        /// Probe CUDA device `device`, perform pre-launch memory budget
        /// admission and deterministic tile selection, warm FFT plans, and stage
        /// all immutable operator/field/seed data onto the device.
        pub(crate) fn new(
            device: u32,
            state: &KStartState,
            cell: &Cell,
            bands: usize,
        ) -> Result<Self, ScfError> {
            let mut session = Session::new(device, None).map_err(cuda_err)?;
            let dims = state.grid.dims();
            let grid_points: usize = dims.iter().product();
            if state.blocks.is_empty() || bands == 0 || grid_points == 0 {
                return Err(ScfError::InvalidInput("CUDA P1 empty blocks/bands/grid"));
            }

            let mut snapshots = Vec::with_capacity(state.blocks.len());
            for block in &state.blocks {
                let snap = block
                    .operator
                    .nc_snapshot(cell.volume_bohr3())
                    .map_err(numerical)?;
                if snap.fft_shape != dims {
                    return Err(ScfError::InvalidInput(
                        "CUDA P1 requires matching single-grid FFT dimensions",
                    ));
                }
                snapshots.push(snap);
            }

            let mut max_cap = bands;
            let mut max_p = 0usize;
            for snap in &snapshots {
                let cap = resident_capacity(snap.global_len, bands, 0);
                max_cap = max_cap.max(cap);
                max_p = max_p.max(snap.beta.cols());
            }

            // Deterministic tile selection: largest candidate tile fitting the
            // session budget + safety reserve. Never alters cutoff/bands/cap.
            let budget = session.budget();
            let fft_ws_1 = session.fft_work_size(dims, 1).map_err(cuda_err)?;
            let fft_ws_3 = session.fft_work_size(dims, 3).map_err(cuda_err)?;
            let mut candidates: Vec<usize> = [16, 12, 8, 6, 4, 2, 1]
                .into_iter()
                .map(|t| t.min(max_cap).max(1))
                .collect();
            candidates.sort_unstable_by(|a, b| b.cmp(a));
            candidates.dedup();

            let mut selected_tile = None;
            let mut min_required = u64::MAX;
            for &t in &candidates {
                let fft_ws_t = session.fft_work_size(dims, t).map_err(cuda_err)?;
                let fft_ws_all = fft_ws_t.saturating_add(fft_ws_3).saturating_add(fft_ws_1);
                let req = estimate_run_bytes(
                    &snapshots,
                    bands,
                    grid_points,
                    t,
                    fft_ws_all,
                    budget.reserve_bytes,
                )?;
                min_required = min_required.min(req);
                if req <= budget.limit_bytes {
                    selected_tile = Some(t);
                    break;
                }
            }
            let tile_width = selected_tile.ok_or_else(|| {
                ScfError::Numerical(format!(
                    "CUDA pre-launch memory budget exceeded: smallest legal plan (tile=1) requires {} bytes > available budget {} bytes (device free at init {} bytes); reduce cutoff/bands or free GPU memory",
                    min_required, budget.limit_bytes, budget.device_free_at_init
                ))
            })?;

            // Stage PBE spectral fields (precomputes Coulomb + Nyquist-zeroed
            // gradients + ionic + optional NLCC core on GPU).
            let plane_offsets = state.fields.plane_offsets();
            let pbe = CudaPbeFields::new(
                &mut session,
                dims,
                cell,
                &plane_offsets,
                &state.ionic,
                state.core_density.as_deref(),
                state.pw92_prefactor,
            )
            .map_err(numerical)?;

            let scratch =
                CudaHamiltonianScratch::new(&mut session, grid_points, tile_width, max_p, max_cap)
                    .map_err(numerical)?;

            let d_rho_dense = session.alloc_f64(grid_points).map_err(cuda_err)?;
            let d_delta_v = session.alloc_f64(grid_points).map_err(cuda_err)?;
            let mut d_zero_f64 = session.alloc_f64(grid_points).map_err(cuda_err)?;
            session.zero_f64(&mut d_zero_f64).map_err(cuda_err)?;

            // Warm FFT plans before the timed SCF loop.
            let mut warm_box = session
                .alloc_c64(grid_points * tile_width.max(3))
                .map_err(cuda_err)?;
            session.zero_c64(&mut warm_box).map_err(cuda_err)?;
            session
                .fft_3d_z2z_forward(dims, tile_width, &mut warm_box)
                .map_err(cuda_err)?;
            session
                .fft_3d_z2z_forward(dims, 3, &mut warm_box)
                .map_err(cuda_err)?;
            session
                .fft_3d_z2z_forward(dims, 1, &mut warm_box)
                .map_err(cuda_err)?;
            drop(warm_box);

            let canonical_on =
                dft_numerics::switches::on(dft_numerics::switches::Id::REFSCF_CANONICAL_CLUSTER);
            let mut workspaces = BTreeMap::new();
            let mut k_states = Vec::with_capacity(snapshots.len());
            let mut next_version = 1u64;

            for (k, snap) in snapshots.iter().enumerate() {
                let rows = snap.local_rows.len();
                let cap = resident_capacity(snap.global_len, bands, 0);
                if let std::collections::btree_map::Entry::Vacant(entry) = workspaces.entry(rows) {
                    let ws = ResidentWorkspace::new(&mut session, rows, bands, cap, canonical_on)
                        .map_err(numerical)?;
                    entry.insert(ws);
                }
                let op =
                    CudaComplexHamiltonian::from_snapshot(&mut session, snap).map_err(numerical)?;
                let seed = &state.orbitals.0[k];
                if seed.rows() != rows || seed.cols() != bands {
                    return Err(ScfError::InvalidInput(
                        "CUDA P1 seed orbital shape mismatch",
                    ));
                }
                let d_orbitals = session.upload_matrix(seed, bands).map_err(cuda_err)?;
                let d_out_x = session.alloc_matrix(rows, bands, bands).map_err(cuda_err)?;
                let d_out_hx = session.alloc_matrix(rows, bands, bands).map_err(cuda_err)?;
                let d_retry_x = session.alloc_matrix(rows, bands, bands).map_err(cuda_err)?;
                let d_kept_hx = session.alloc_matrix(rows, bands, bands).map_err(cuda_err)?;
                let d_kept_work_hx = session.alloc_matrix(rows, bands, bands).map_err(cuda_err)?;
                let d_kept_veff = session.alloc_f64(grid_points).map_err(cuda_err)?;
                let ver = next_version;
                next_version += 1;
                k_states.push(ResidentKState {
                    op,
                    d_orbitals,
                    d_out_x,
                    d_out_hx,
                    d_retry_x,
                    d_kept_hx,
                    d_kept_work_hx,
                    d_kept_veff,
                    kept_meta: None,
                    orbital_version: ver,
                    out_orbital_version: 0,
                });
            }

            session.synchronize().map_err(cuda_err)?;

            Ok(Self {
                session,
                gpu_device: device,
                tile_width,
                bands,
                pbe,
                scratch,
                d_rho_dense,
                d_delta_v,
                d_zero_f64,
                workspaces,
                k_states,
                current_epoch: 0,
                current_v0: 0.0,
                cached_veff_density_key: None,
                primary_solves: 0,
                redo_solves: 0,
                verification_solves: 0,
                kept_hx_hits: 0,
                kept_hx_invalidations: 0,
                kept_preserve: false,
                next_version,
            })
        }

        pub(crate) fn set_kept_preserve(&mut self, preserve: bool) {
            self.kept_preserve = preserve;
        }

        /// Promote the most recent map's resident output orbitals `d_out_x` to
        /// become the input orbitals `d_orbitals` for the next map/redo/verification.
        pub(crate) fn accept_output_orbitals(&mut self) -> Result<(), ScfError> {
            for ks in &mut self.k_states {
                std::mem::swap(&mut ks.d_orbitals, &mut ks.d_out_x);
                ks.orbital_version = ks.out_orbital_version;
            }
            Ok(())
        }

        /// Copy `d_out_x` -> `d_orbitals` before verification so `d_orbitals`
        /// preserves the stopped map's exact delivered eigenvectors across the
        /// verification solve.
        pub(crate) fn stage_output_for_verification(&mut self) -> Result<(), ScfError> {
            for ks in &mut self.k_states {
                self.session
                    .copy_columns(ks.d_out_x.view(), ks.d_orbitals.view_mut())
                    .map_err(cuda_err)?;
                ks.orbital_version = ks.out_orbital_version;
            }
            Ok(())
        }

        /// Restore the stopped map's exact eigenvectors from `d_orbitals` back
        /// into `d_out_x` after verification completes (matches CPU `k_driver`
        /// delivering `step.solve.eigenvectors` rather than `check`).
        pub(crate) fn restore_stopped_output_after_verification(&mut self) -> Result<(), ScfError> {
            for ks in &mut self.k_states {
                self.session
                    .copy_columns(ks.d_orbitals.view(), ks.d_out_x.view_mut())
                    .map_err(cuda_err)?;
                ks.out_orbital_version = ks.orbital_version;
            }
            Ok(())
        }

        /// Evaluate Hartree + hybrid host-XC PBE fields on GPU (or reuse cached
        /// host `Fields` while keeping `d_veff` synchronized on GPU).
        pub(in crate::refscf) fn cached_fields<K: Collective>(
            &mut self,
            state: &mut KStartState,
            comm: &K,
            cell: &Cell,
            density: &[f64],
            cache: &mut Option<(Vec<f64>, Fields)>,
        ) -> Result<Fields, ScfError> {
            if let Some((cached_density, fields)) = cache
                && cached_density.len() == density.len()
                && cached_density
                    .iter()
                    .zip(density)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            {
                let already_resident = self.cached_veff_density_key.as_deref().is_some_and(|k| {
                    k.len() == density.len()
                        && k.iter()
                            .zip(density)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                });
                if !already_resident {
                    self.current_v0 = self
                        .pbe
                        .install_cached_hxc_planes(&mut self.session, &fields.hxc)
                        .map_err(numerical)?;
                    self.cached_veff_density_key = Some(density.to_vec());
                }
                return Ok(fields.clone());
            }

            // Preserve exact CPU negative-density screening audit & error policy.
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
                    Some(state.electrons),
                    None,
                )?;
            }

            let out = self
                .pbe
                .evaluate(&mut self.session, density, screening)
                .map_err(numerical)?;
            self.current_v0 = out.v0_ha;
            self.cached_veff_density_key = Some(density.to_vec());

            let nlcc = match (out.core_electrons, out.core_potential_integral_ha) {
                (Some(ce), Some(cpi)) => Some(CoreXcLedger {
                    core_electrons: ce,
                    core_potential_integral_ha: cpi,
                    valence_potential_integral_ha: out.xc_integral_ha,
                }),
                _ => None,
            };
            let fields = Fields {
                hartree: out.hartree_ha,
                xc: out.xc_ha,
                xc_integral: out.xc_integral_ha,
                nlcc,
                solvation: None,
                hxc: out.hxc_planes,
                vh: out.vh_planes,
            };
            *cache = Some((density.to_vec(), fields.clone()));
            Ok(fields)
        }

        /// Solve all k-points on GPU (primary, redo, or verification map),
        /// accumulate density on GPU, and return per-k terms + host density.
        #[allow(clippy::too_many_arguments)]
        pub(in crate::refscf) fn solve_all_k(
            &mut self,
            state: &KStartState,
            occupations: &[f64],
            ethr_ry: f64,
            first_step: bool,
            diagnostics: bool,
            lean: bool,
            is_redo: bool,
            is_verification: bool,
        ) -> Result<
            (
                Vec<k_map::KTerms>,
                Vec<f64>,
                std::time::Duration,
                std::time::Duration,
            ),
            ScfError,
        > {
            self.current_epoch = self
                .current_epoch
                .checked_add(1)
                .ok_or(ScfError::InvalidInput("CUDA potential epoch overflow"))?;
            let epoch = self.current_epoch;
            let v0 = self.current_v0;
            let bands = self.bands;
            let occupied = occupations.iter().filter(|&&f| f > 0.0).count();
            let first_empty_rule =
                dft_numerics::switches::on(dft_numerics::switches::Id::K_FIRST_EMPTY_RULE);

            self.session
                .zero_f64(&mut self.d_rho_dense)
                .map_err(cuda_err)?;

            let mut terms = Vec::with_capacity(self.k_states.len());
            let mut diag_time = std::time::Duration::ZERO;
            let mut dens_time = std::time::Duration::ZERO;

            for k in 0..self.k_states.len() {
                let ks = &mut self.k_states[k];
                ks.op.install_potential_epoch(epoch).map_err(numerical)?;
                let diagonal: Vec<f64> = ks.op.diagonal_static().iter().map(|v| v + v0).collect();

                // Resident KeptHx preparation: ΔV update on GPU on exact identity/version hit,
                // or fresh GPU H apply on miss.
                let mut use_kept = false;
                if let Some(meta) = ks.kept_meta.as_ref() {
                    let hit = Arc::ptr_eq(&meta.identity, ks.op.identity())
                        && epoch > meta.epoch
                        && meta.orbital_version == ks.orbital_version;
                    if hit {
                        self.session
                            .sub_f64(self.pbe.veff_dense(), &ks.d_kept_veff, &mut self.d_delta_v)
                            .map_err(cuda_err)?;
                        let delta_norm2 = self
                            .session
                            .dot_f64(&self.d_delta_v, &self.d_delta_v)
                            .map_err(cuda_err)?;
                        self.session
                            .copy_columns(ks.d_kept_hx.view(), ks.d_kept_work_hx.view_mut())
                            .map_err(cuda_err)?;
                        if delta_norm2 != 0.0 {
                            ks.op
                                .add_local_change_resident(
                                    &mut self.session,
                                    &self.d_delta_v,
                                    &ks.d_orbitals,
                                    bands,
                                    &mut ks.d_kept_work_hx,
                                    &mut self.scratch,
                                )
                                .map_err(numerical)?;
                        }
                        use_kept = true;
                        self.kept_hx_hits += 1;
                    } else {
                        if !self.kept_preserve {
                            ks.kept_meta = None;
                        }
                        self.kept_hx_invalidations += 1;
                    }
                }

                let mut options = ref_davidson::Options::new(bands, ethr_ry / 2.0, occupied);
                options.residual_guard_max_threshold_ha =
                    ref_davidson::Options::OCCUPIED_RESIDUAL_GUARD_KPOINT_MAX_THRESHOLD_HA;
                options.first_step = first_step && !first_empty_rule;
                options.return_hx = true;
                options.profile = diagnostics;

                let solve_clock = Instant::now();
                let rows = ks.op.rows();
                let ws = self
                    .workspaces
                    .get_mut(&rows)
                    .ok_or(ScfError::InvalidInput("CUDA missing resident workspace"))?;

                let mut calls = Vec::new();
                let mut sol = {
                    let mut adapter = ResidentOpAdapter {
                        session: &mut self.session,
                        op: &ks.op,
                        veff_dense: self.pbe.veff_dense(),
                        epoch,
                        scratch: &mut self.scratch,
                    };
                    let init_hx = use_kept.then_some(&ks.d_kept_work_hx);
                    solve_resident(
                        &mut adapter,
                        &ks.d_orbitals,
                        init_hx,
                        &diagonal,
                        options,
                        ws,
                        &mut ks.d_out_x,
                        Some(&mut ks.d_out_hx),
                    )
                    .map_err(numerical)?
                };
                if is_verification {
                    self.verification_solves += 1;
                } else if is_redo {
                    self.redo_solves += 1;
                } else {
                    self.primary_solves += 1;
                }

                let guard_bands = options.residual_guard_count();
                let guard_active =
                    guard_bands > 0 && options.occupied_residual_threshold(0).is_some();
                for retry in 0..6 {
                    calls.push(resident_solve_record(
                        &mut sol,
                        ethr_ry,
                        first_step && retry == 0,
                        diagnostics,
                    ));
                    let occupied_done = !guard_active
                        || sol.converged[..guard_bands].iter().all(|&v| v)
                        || sol.record.iterations.len() < options.max_iterations;
                    if occupied_done
                        && sol.converged.iter().filter(|&&v| !v).count() <= 5.max(bands / 4)
                    {
                        break;
                    }
                    if retry == 5 {
                        return Err(ScfError::InvalidInput(
                            "complex reference Davidson exhausted six calls",
                        ));
                    }
                    options.first_step = false;
                    self.session
                        .copy_columns(ks.d_out_x.view(), ks.d_retry_x.view_mut())
                        .map_err(cuda_err)?;
                    let mut adapter = ResidentOpAdapter {
                        session: &mut self.session,
                        op: &ks.op,
                        veff_dense: self.pbe.veff_dense(),
                        epoch,
                        scratch: &mut self.scratch,
                    };
                    sol = solve_resident(
                        &mut adapter,
                        &ks.d_retry_x,
                        None,
                        &diagonal,
                        options,
                        ws,
                        &mut ks.d_out_x,
                        Some(&mut ks.d_out_hx),
                    )
                    .map_err(numerical)?;
                    if is_verification {
                        self.verification_solves += 1;
                    } else {
                        self.redo_solves += 1;
                    }
                }
                diag_time += solve_clock.elapsed();

                let dens_clock = Instant::now();
                let weight = state.blocks[k].point.weight;
                let weights: Vec<f64> = occupations.iter().map(|f| f * weight).collect();

                // True squared residual norms on GPU: ||H x - eps x||^2.
                let r2 = self
                    .session
                    .residual_norm_sqr(ks.d_out_x.view(), ks.d_out_hx.view(), &sol.eigenvalues)
                    .map_err(cuda_err)?;

                let (kinetic, nonlocal) = if !lean {
                    let (kin, nl) = ks
                        .op
                        .band_kinetic_and_nonlocal_resident(
                            &mut self.session,
                            &ks.d_out_x,
                            &weights,
                            &mut self.scratch,
                        )
                        .map_err(numerical)?;
                    (kin, Some(nl))
                } else {
                    (Vec::new(), None)
                };

                // Accumulate band density into resident `d_rho_dense` in exact
                // ascending k and band order.
                ks.op
                    .accumulate_density_resident(
                        &mut self.session,
                        &ks.d_out_x,
                        &weights,
                        &mut self.d_rho_dense,
                        &mut self.scratch,
                    )
                    .map_err(numerical)?;

                let out_ver = self.next_version;
                self.next_version += 1;
                ks.out_orbital_version = out_ver;
                if !self.kept_preserve {
                    self.session
                        .copy_columns(ks.d_out_hx.view(), ks.d_kept_hx.view_mut())
                        .map_err(cuda_err)?;
                    self.session
                        .add_f64(self.pbe.veff_dense(), &self.d_zero_f64, &mut ks.d_kept_veff)
                        .map_err(cuda_err)?;
                    ks.kept_meta = Some(KeptMeta {
                        identity: Arc::clone(ks.op.identity()),
                        epoch,
                        orbital_version: out_ver,
                    });
                }
                dens_time += dens_clock.elapsed();

                terms.push(k_map::KTerms {
                    per_k: k_map::PerK {
                        eigenvalues: sol.eigenvalues,
                        residuals: Vec::new(),
                        converged: sol.converged,
                        calls,
                    },
                    kinetic,
                    nonlocal,
                    r2,
                    warm: use_kept,
                    becsum: Vec::new(),
                });
            }

            let dl_clock = Instant::now();
            let density = self
                .pbe
                .download_density_planes(&mut self.session, &self.d_rho_dense)
                .map_err(numerical)?;
            dens_time += dl_clock.elapsed();

            Ok((terms, density, diag_time, dens_time))
        }

        /// Compute deferred audit kinetic & nonlocal terms directly on GPU from
        /// the resident converged orbitals (`d_out_x`).
        pub(crate) fn audit_kinetic_and_nonlocal(
            &mut self,
            state: &KStartState,
            occupations: &[f64],
        ) -> Result<(f64, f64), ScfError> {
            let mut kinetic = 0.0;
            let mut nonlocal = 0.0;
            for (k, ks) in self.k_states.iter().enumerate() {
                let weight = state.blocks[k].point.weight;
                let weights: Vec<f64> = occupations.iter().map(|f| f * weight).collect();
                let (kin_bands, nl) = ks
                    .op
                    .band_kinetic_and_nonlocal_resident(
                        &mut self.session,
                        &ks.d_out_x,
                        &weights,
                        &mut self.scratch,
                    )
                    .map_err(numerical)?;
                for v in kin_bands {
                    kinetic += v;
                }
                nonlocal += nl;
            }
            Ok((kinetic, nonlocal))
        }

        /// Synchronize device stream, download final delivered orbitals once
        /// into host `KOrbitals`, and produce the complete [`GpuRunReport`].
        pub(crate) fn finish_and_materialize(
            &mut self,
        ) -> Result<(KOrbitals, GpuRunReport), ScfError> {
            self.session.synchronize().map_err(cuda_err)?;
            let mut host_orbitals = Vec::with_capacity(self.k_states.len());
            for ks in &self.k_states {
                let mat: ComplexMatrix = self
                    .session
                    .download_matrix(&ks.d_out_x)
                    .map_err(cuda_err)?;
                host_orbitals.push(Arc::new(mat));
            }
            self.session.synchronize().map_err(cuda_err)?;
            let prov = self.session.provenance().clone();
            let c = self.session.counters();
            let report = GpuRunReport {
                requested_backend: "cuda".to_string(),
                actual_backend: "cuda".to_string(),
                device_name: prov.device_name,
                device_uuid: prov.device_uuid,
                gpu_device: self.gpu_device,
                driver_version: prov.driver_version,
                toolkit_version: prov.toolkit_version,
                kernel_manifest_sha256: prov.kernel_manifest_sha256,
                memory_budget_bytes: prov.memory_budget_bytes,
                peak_device_bytes: c.peak_device_bytes,
                h2d_bytes: c.h2d_bytes,
                h2d_calls: c.h2d_calls,
                d2h_bytes: c.d2h_bytes,
                d2h_calls: c.d2h_calls,
                fft_calls: c.fft_calls,
                h_apply_calls: c.h_apply_calls,
                gemm_calls: c.gemm_calls,
                density_calls: c.density_calls,
                pbe_spectral_calls: c.pbe_spectral_calls,
                primary_solves: self.primary_solves,
                redo_solves: self.redo_solves,
                verification_solves: self.verification_solves,
                tile_width: self.tile_width,
                kernel_launches: c.kernel_calls,
                gpu_elapsed_ms: c.gpu_elapsed_ms,
                cold_init_ms: c.cold_init_ms,
                plan_build_ms: c.plan_build_ms,
                kept_hx_hits: self.kept_hx_hits,
                kept_hx_invalidations: self.kept_hx_invalidations,
            };
            Ok((KOrbitals(host_orbitals), report))
        }
    }

    fn resident_solve_record(
        solve: &mut ResidentSolution,
        ethr: f64,
        first: bool,
        diagnostics: bool,
    ) -> SolveRecord {
        let r = &solve.record;
        let unconverged = solve.converged.iter().filter(|&&v| !v).count();
        SolveRecord {
            ethr_ry: ethr,
            first_step: first,
            iterations: r.iterations.len(),
            active_bands: r.iterations.iter().map(|i| i.active_bands.len()).collect(),
            h_columns: r.h_columns,
            reduced_orders: std::iter::once(&r.setup)
                .chain(&r.iterations)
                .chain(std::iter::once(&r.finish))
                .filter(|i| i.reduced_solves > 0)
                .map(|i| i.reduced_order)
                .collect(),
            restarts: r.restarts,
            unconverged,
            ritz_changes_ha: std::mem::take(&mut solve.ritz_changes_ha),
            inner_clocks: diagnostics.then(|| {
                let mut stages = [0.; 8];
                for row in std::iter::once(&r.setup)
                    .chain(&r.iterations)
                    .chain(std::iter::once(&r.finish))
                {
                    for (sum, seconds) in stages.iter_mut().zip(row.seconds) {
                        *sum += seconds;
                    }
                }
                (r.total_seconds, stages)
            }),
            ritz_values_ha: std::mem::take(&mut solve.ritz_values_ha),
            band_thresholds_ha: solve.band_thresholds_ha.clone(),
            corrections: r
                .iterations
                .iter()
                .map(|i| CorrectionRecord {
                    active_bands: i.active_bands.clone(),
                    basis_before: i.basis_before,
                    h_columns: i.h_columns,
                    reduced_order: i.reduced_order,
                    repairs: i.repairs,
                    dropped_corrections: i.dropped_corrections,
                    restarts: i.restarts,
                })
                .collect(),
            repairs: r.iterations.iter().map(|i| i.repairs).sum(),
            dropped_corrections: r.iterations.iter().map(|i| i.dropped_corrections).sum(),
        }
    }
}
