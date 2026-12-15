//! Typed CUDA backend errors, provenance, counters, and memory-budget admission.
//!
//! Available on all builds (both CPU-only and `--features cuda`) so upper
//! crates can inspect errors, provenance, and budgets without feature-gating
//! their type signatures.

use thiserror::Error;

/// Typed, non-recoverable backend error taxonomy (never silently recovered on CPU).
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CudaError {
    #[error("CUDA unsupported: {0}")]
    Unsupported(String),
    #[error("CUDA shape/layout mismatch: {0}")]
    Shape(String),
    #[error("CUDA session/context mismatch: {0}")]
    ContextMismatch(String),
    #[error(
        "CUDA out of memory: requested {requested_bytes} B, current {current_bytes} B, \
         budget {budget_bytes} B (device free: {device_free_bytes:?}): {reason}"
    )]
    OutOfMemory {
        requested_bytes: u64,
        budget_bytes: u64,
        current_bytes: u64,
        device_free_bytes: Option<u64>,
        reason: String,
    },
    #[error("CUDA non-finite value detected: {0}")]
    NonFinite(String),
    #[error("CUDA library failure ({library}): {detail}")]
    LibraryFailure { library: String, detail: String },
    #[error("CUDA device lost / sticky error: {0}")]
    DeviceLost(String),
    #[error("CUDA session poisoned by prior failure: {0}")]
    Poisoned(String),
    #[error("CUDA solver did not converge: {0}")]
    NotConverged(String),
}

/// Hardware, driver, toolkit, and AOT kernel provenance captured at session admission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceProvenance {
    pub device_name: String,
    pub device_uuid: String,
    pub gpu_device: u32,
    pub device_count: u32,
    pub compute_capability: (i32, i32),
    pub driver_version: String,
    pub toolkit_version: String,
    pub driver_version_raw: i32,
    pub cublas_version: i32,
    pub cufft_version: i32,
    pub kernel_arch: String,
    pub kernel_compiler_flags: String,
    pub kernel_source_sha256: String,
    pub kernel_cubin_sha256: String,
    pub kernel_manifest_sha256: String,
    pub loaded_libraries: Vec<String>,
    pub device_total_bytes: u64,
    pub device_free_at_admission_bytes: u64,
    pub memory_budget_bytes: u64,
}

/// Exact transfer, launch, and memory high-water counters for one CUDA session.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BackendCounters {
    pub peak_device_bytes: u64,
    pub current_device_bytes: u64,
    pub allocation_count: u64,
    pub free_count: u64,
    pub fft_workspace_bytes: u64,
    pub h2d_bytes: u64,
    pub h2d_calls: u64,
    pub d2h_bytes: u64,
    pub d2h_calls: u64,
    pub d2d_bytes: u64,
    pub d2d_calls: u64,
    pub fft_calls: u64,
    pub fft_forward_calls: u64,
    pub fft_inverse_calls: u64,
    pub gemm_calls: u64,
    pub kernel_calls: u64,
    pub h_apply_calls: u64,
    pub density_calls: u64,
    pub pbe_spectral_calls: u64,
    pub sync_calls: u64,
    pub gpu_elapsed_ms: f64,
    pub cold_init_ms: f64,
    pub plan_build_ms: f64,
}

/// Pre-launch admission & live memory tracker for a single CUDA session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryBudget {
    pub limit_bytes: u64,
    pub reserve_bytes: u64,
    pub current_bytes: u64,
    pub peak_bytes: u64,
    pub allocation_count: u64,
    pub free_count: u64,
    pub fft_workspace_bytes: u64,
    pub device_free_at_init: u64,
    pub device_total_at_init: u64,
}

impl MemoryBudget {
    /// Construct a budget tracker with an explicit hard cap and safety reserve.
    pub fn new(
        limit_bytes: u64,
        reserve_bytes: u64,
        device_free_at_init: u64,
        device_total_at_init: u64,
    ) -> Self {
        Self {
            limit_bytes,
            reserve_bytes,
            current_bytes: 0,
            peak_bytes: 0,
            allocation_count: 0,
            free_count: 0,
            fft_workspace_bytes: 0,
            device_free_at_init,
            device_total_at_init,
        }
    }

    /// Remaining allocatable bytes under the budget limit.
    pub fn remaining(&self) -> u64 {
        self.limit_bytes.saturating_sub(self.current_bytes)
    }

    /// Check and reserve `bytes` before performing a device allocation.
    pub fn admit(&mut self, bytes: u64, label: &str) -> Result<(), CudaError> {
        let next = self
            .current_bytes
            .checked_add(bytes)
            .ok_or_else(|| CudaError::OutOfMemory {
                requested_bytes: bytes,
                budget_bytes: self.limit_bytes,
                current_bytes: self.current_bytes,
                device_free_bytes: Some(self.device_free_at_init),
                reason: format!("byte counter overflow allocating {label}"),
            })?;
        if next > self.limit_bytes {
            return Err(CudaError::OutOfMemory {
                requested_bytes: bytes,
                budget_bytes: self.limit_bytes,
                current_bytes: self.current_bytes,
                device_free_bytes: Some(self.device_free_at_init),
                reason: format!(
                    "allocation of {label} exceeds session memory budget (reduce tile size or free memory)"
                ),
            });
        }
        self.current_bytes = next;
        self.peak_bytes = self.peak_bytes.max(next);
        self.allocation_count += 1;
        Ok(())
    }

    /// Release `bytes` previously admitted to this budget.
    pub fn release(&mut self, bytes: u64) {
        self.current_bytes = self.current_bytes.saturating_sub(bytes);
        self.free_count += 1;
    }

    /// Track cuFFT internal workspace bytes against the budget.
    pub fn admit_fft_workspace(&mut self, bytes: u64) -> Result<(), CudaError> {
        self.admit(bytes, "cufft_plan_workspace")?;
        self.fft_workspace_bytes = self.fft_workspace_bytes.saturating_add(bytes);
        Ok(())
    }

    /// Release cuFFT workspace bytes when a plan is destroyed.
    pub fn release_fft_workspace(&mut self, bytes: u64) {
        self.release(bytes);
        self.fft_workspace_bytes = self.fft_workspace_bytes.saturating_sub(bytes);
    }
}

/// Checked liveness-table specification for a complex P1 SCF solve (Design §4).
#[derive(Debug, Clone, Copy, Default)]
pub struct ComplexSolveMemorySpec {
    pub g_rows: usize,
    pub bands: usize,
    pub max_subspace: usize,
    pub projectors: usize,
    pub tile_cols: usize,
    pub grid_points: usize,
    pub q_projected_mats: usize,
    pub n_real_fields: usize,
    pub n_diag_vecs: usize,
    pub coupling_elements: usize,
    pub retained_g_elements: usize,
    pub retained_plane_samples: usize,
    pub other_complex_grids: usize,
    pub index_bytes: u64,
    pub fft_workspace_bytes: u64,
    pub blas_workspace_bytes: u64,
    pub context_reserve_bytes: u64,
    pub staging_bytes: u64,
}

impl ComplexSolveMemorySpec {
    /// Checked byte estimate from BAANDI-GPU-DESIGN §4:
    /// `16 * [g*(2m + 2b + 2t + p) + 2pt + Nt + q*m^2]`
    /// `+ 8 * [nfield*N + ndiag*g + coupling_elements]`
    /// `+ 16 * [retained_G + retained_planes + other_complex_grids]`
    /// `+ index + FFT/BLAS workspaces + context reserve + staging`.
    pub fn estimate_bytes(&self) -> Result<u64, CudaError> {
        let ovf = || CudaError::Shape("memory budget byte calculation overflowed u64".into());
        let g = self.g_rows as u64;
        let b = self.bands as u64;
        let m = self.max_subspace as u64;
        let p = self.projectors as u64;
        let t = self.tile_cols as u64;
        let n = self.grid_points as u64;
        let q = self.q_projected_mats as u64;

        let cols_factor = 2u64
            .checked_mul(m)
            .and_then(|x| x.checked_add(2u64.checked_mul(b)?))
            .and_then(|x| x.checked_add(2u64.checked_mul(t)?))
            .and_then(|x| x.checked_add(p))
            .ok_or_else(ovf)?;

        let c_elems_1 = g
            .checked_mul(cols_factor)
            .and_then(|x| x.checked_add(2u64.checked_mul(p)?.checked_mul(t)?))
            .and_then(|x| x.checked_add(n.checked_mul(t)?))
            .and_then(|x| x.checked_add(q.checked_mul(m)?.checked_mul(m)?))
            .ok_or_else(ovf)?;

        let r_elems = (self.n_real_fields as u64)
            .checked_mul(n)
            .and_then(|x| x.checked_add((self.n_diag_vecs as u64).checked_mul(g)?))
            .and_then(|x| x.checked_add(self.coupling_elements as u64))
            .ok_or_else(ovf)?;

        let c_elems_2 = (self.retained_g_elements as u64)
            .checked_add(self.retained_plane_samples as u64)
            .and_then(|x| x.checked_add(self.other_complex_grids as u64))
            .ok_or_else(ovf)?;

        let total = 16u64
            .checked_mul(c_elems_1)
            .and_then(|x| x.checked_add(8u64.checked_mul(r_elems)?))
            .and_then(|x| x.checked_add(16u64.checked_mul(c_elems_2)?))
            .and_then(|x| x.checked_add(self.index_bytes))
            .and_then(|x| x.checked_add(self.fft_workspace_bytes))
            .and_then(|x| x.checked_add(self.blas_workspace_bytes))
            .and_then(|x| x.checked_add(self.context_reserve_bytes))
            .and_then(|x| x.checked_add(self.staging_bytes))
            .ok_or_else(ovf)?;

        Ok(total)
    }
}
