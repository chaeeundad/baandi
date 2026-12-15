//! Safe, neutral CUDA FP64 backend facade for `dft-physics`, `dft-solvers`,
//! `dft-engine`, and `dft-cli`.
//!
//! - Contains ZERO `unsafe` code (`dft-numerics` denies `unsafe_code`).
//! - Exposes ZERO vendor/CUDA types or raw pointers.
//! - Compiles cleanly with or without `--features cuda`.
//! - When compiled with `--features cuda`, CUDA/cuBLAS/cuFFT shared libraries
//!   are loaded lazily ONLY when [`Session::new`] is called; CPU execution on
//!   a driverless host never touches any NVIDIA library.
//! - Includes [`MockCudaSession`] for host-only testing of delayed completion,
//!   budget admission, stale-epoch guards, and poisoned-session latching on
//!   driverless CI hosts.

use crate::linalg::{ComplexMatrix, MatrixOp};
use num_complex::Complex64;
use std::marker::PhantomData;

/// True when `dft-numerics` was compiled with `--features cuda`.
pub const CUDA_COMPILED: bool = cfg!(feature = "cuda");

// ---------------------------------------------------------------------------
// Neutral error, provenance, counters, and budget types
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
pub use dft_cuda::{
    BackendCounters, ComplexSolveMemorySpec, CudaError, DeviceProvenance, MemoryBudget,
};

#[cfg(not(feature = "cuda"))]
mod stub_types {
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

        pub fn remaining(&self) -> u64 {
            self.limit_bytes.saturating_sub(self.current_bytes)
        }

        pub fn admit(&mut self, bytes: u64, label: &str) -> Result<(), CudaError> {
            let next =
                self.current_bytes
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
                    reason: format!("allocation of {label} exceeds session memory budget"),
                });
            }
            self.current_bytes = next;
            self.peak_bytes = self.peak_bytes.max(next);
            self.allocation_count += 1;
            Ok(())
        }

        pub fn release(&mut self, bytes: u64) {
            self.current_bytes = self.current_bytes.saturating_sub(bytes);
            self.free_count += 1;
        }
    }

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

            16u64
                .checked_mul(c_elems_1)
                .and_then(|x| x.checked_add(8u64.checked_mul(r_elems)?))
                .and_then(|x| x.checked_add(16u64.checked_mul(c_elems_2)?))
                .and_then(|x| x.checked_add(self.index_bytes))
                .and_then(|x| x.checked_add(self.fft_workspace_bytes))
                .and_then(|x| x.checked_add(self.blas_workspace_bytes))
                .and_then(|x| x.checked_add(self.context_reserve_bytes))
                .and_then(|x| x.checked_add(self.staging_bytes))
                .ok_or_else(ovf)
        }
    }
}

#[cfg(not(feature = "cuda"))]
pub use stub_types::{
    BackendCounters, ComplexSolveMemorySpec, CudaError, DeviceProvenance, MemoryBudget,
};

/// Contract aliases matching both the design document and `#333`.
pub type BackendError = CudaError;
pub type CudaSession = Session;
pub type CudaProbeInfo = DeviceProvenance;
pub type CudaCounters = BackendCounters;
pub type DeviceRealVec = DeviceBuffer<f64>;
pub type DeviceIndexMap = DeviceBuffer<u32>;

mod sealed {
    pub trait Sealed {}
    impl Sealed for f64 {}
    impl Sealed for num_complex::Complex64 {}
    impl Sealed for u32 {}
}

/// Element types permitted in [`DeviceBuffer<T>`].
pub trait DeviceElement: sealed::Sealed + Copy + 'static {
    const ELEM_BYTES: usize;
    const TYPE_LABEL: &'static str;
}

impl DeviceElement for f64 {
    const ELEM_BYTES: usize = 8;
    const TYPE_LABEL: &'static str = "f64";
}

impl DeviceElement for Complex64 {
    const ELEM_BYTES: usize = 16;
    const TYPE_LABEL: &'static str = "Complex64";
}

impl DeviceElement for u32 {
    const ELEM_BYTES: usize = 4;
    const TYPE_LABEL: &'static str = "u32";
}

// Compile-time ABI size & alignment assertions for interleaved binary64 complex pairs.
const _: () = {
    assert!(std::mem::size_of::<f64>() == 8);
    assert!(std::mem::align_of::<f64>() == 8);
    assert!(std::mem::size_of::<Complex64>() == 16);
    assert!(std::mem::align_of::<Complex64>() == 8);
    assert!(std::mem::size_of::<u32>() == 4);
};

// ---------------------------------------------------------------------------
// Opaque RAII Device Buffers and Matrix Views (ZERO raw pointers exposed)
// ---------------------------------------------------------------------------

/// Typed RAII device buffer owned by a single [`Session`].
pub struct DeviceBuffer<T: DeviceElement> {
    #[cfg(feature = "cuda")]
    raw: dft_cuda::RawDeviceBuf,
    #[cfg(not(feature = "cuda"))]
    session_id: u64,
    len: usize,
    _marker: PhantomData<T>,
}

impl<T: DeviceElement> DeviceBuffer<T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn byte_len(&self) -> usize {
        self.len * T::ELEM_BYTES
    }

    pub fn session_id(&self) -> u64 {
        #[cfg(feature = "cuda")]
        {
            self.raw.session_id()
        }
        #[cfg(not(feature = "cuda"))]
        {
            self.session_id
        }
    }
}

/// Column-major resident complex matrix (`rows x cols`, `ld >= rows`, `capacity_cols >= cols`).
pub struct DeviceComplexMatrix {
    buf: DeviceBuffer<Complex64>,
    rows: usize,
    cols: usize,
    ld: usize,
    capacity_cols: usize,
}

impl DeviceComplexMatrix {
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn ld(&self) -> usize {
        self.ld
    }

    pub fn capacity_cols(&self) -> usize {
        self.capacity_cols
    }

    pub fn byte_len(&self) -> usize {
        self.buf.byte_len()
    }

    pub fn session_id(&self) -> u64 {
        self.buf.session_id()
    }

    /// Change active column count within preallocated `capacity_cols` (zero allocation).
    pub fn reshape_cols(&mut self, new_cols: usize) -> Result<(), BackendError> {
        if new_cols > self.capacity_cols {
            return Err(BackendError::Shape(format!(
                "reshape_cols({new_cols}) exceeds capacity_cols {}",
                self.capacity_cols
            )));
        }
        self.cols = new_cols;
        Ok(())
    }

    /// Immutable view of all active `0..self.cols` columns.
    pub fn view(&self) -> MatrixView<'_> {
        MatrixView {
            buf: &self.buf,
            rows: self.rows,
            cols: self.cols,
            ld: self.ld,
            col_offset: 0,
        }
    }

    /// Immutable sub-panel view of columns `col_offset..col_offset+cols`.
    pub fn view_cols(
        &self,
        col_offset: usize,
        cols: usize,
    ) -> Result<MatrixView<'_>, BackendError> {
        let end = col_offset
            .checked_add(cols)
            .ok_or_else(|| BackendError::Shape("view_cols offset overflow".into()))?;
        if end > self.capacity_cols {
            return Err(BackendError::Shape(format!(
                "view_cols({col_offset}, {cols}) exceeds capacity_cols {}",
                self.capacity_cols
            )));
        }
        Ok(MatrixView {
            buf: &self.buf,
            rows: self.rows,
            cols,
            ld: self.ld,
            col_offset,
        })
    }

    /// Mutable view of all active `0..self.cols` columns.
    pub fn view_mut(&mut self) -> MatrixViewMut<'_> {
        MatrixViewMut {
            buf: &mut self.buf,
            rows: self.rows,
            cols: self.cols,
            ld: self.ld,
            col_offset: 0,
        }
    }

    /// Mutable sub-panel view of columns `col_offset..col_offset+cols`.
    pub fn view_cols_mut(
        &mut self,
        col_offset: usize,
        cols: usize,
    ) -> Result<MatrixViewMut<'_>, BackendError> {
        let end = col_offset
            .checked_add(cols)
            .ok_or_else(|| BackendError::Shape("view_cols_mut offset overflow".into()))?;
        if end > self.capacity_cols {
            return Err(BackendError::Shape(format!(
                "view_cols_mut({col_offset}, {cols}) exceeds capacity_cols {}",
                self.capacity_cols
            )));
        }
        Ok(MatrixViewMut {
            buf: &mut self.buf,
            rows: self.rows,
            cols,
            ld: self.ld,
            col_offset,
        })
    }
}

/// Immutable neutral view into a column-major [`DeviceComplexMatrix`].
#[derive(Clone, Copy)]
pub struct MatrixView<'a> {
    buf: &'a DeviceBuffer<Complex64>,
    rows: usize,
    cols: usize,
    ld: usize,
    col_offset: usize,
}

impl<'a> MatrixView<'a> {
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn ld(&self) -> usize {
        self.ld
    }

    pub fn col_offset(&self) -> usize {
        self.col_offset
    }

    pub fn session_id(&self) -> u64 {
        self.buf.session_id()
    }

    pub fn sub_cols(&self, rel_offset: usize, cols: usize) -> Result<MatrixView<'a>, BackendError> {
        let end = rel_offset
            .checked_add(cols)
            .ok_or_else(|| BackendError::Shape("sub_cols overflow".into()))?;
        if end > self.cols {
            return Err(BackendError::Shape(format!(
                "sub_cols({rel_offset}, {cols}) exceeds view cols {}",
                self.cols
            )));
        }
        Ok(MatrixView {
            buf: self.buf,
            rows: self.rows,
            cols,
            ld: self.ld,
            col_offset: self.col_offset + rel_offset,
        })
    }

    #[cfg(feature = "cuda")]
    fn byte_offset(&self) -> Result<usize, BackendError> {
        self.col_offset
            .checked_mul(self.ld)
            .and_then(|v| v.checked_mul(16))
            .ok_or_else(|| BackendError::Shape("matrix byte offset overflow".into()))
    }
}

/// Mutable neutral view into a column-major [`DeviceComplexMatrix`].
pub struct MatrixViewMut<'a> {
    buf: &'a mut DeviceBuffer<Complex64>,
    rows: usize,
    cols: usize,
    ld: usize,
    col_offset: usize,
}

impl<'a> MatrixViewMut<'a> {
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn ld(&self) -> usize {
        self.ld
    }

    pub fn col_offset(&self) -> usize {
        self.col_offset
    }

    pub fn session_id(&self) -> u64 {
        self.buf.session_id()
    }

    pub fn as_view(&self) -> MatrixView<'_> {
        MatrixView {
            buf: self.buf,
            rows: self.rows,
            cols: self.cols,
            ld: self.ld,
            col_offset: self.col_offset,
        }
    }

    #[cfg(feature = "cuda")]
    fn byte_offset(&self) -> Result<usize, BackendError> {
        self.col_offset
            .checked_mul(self.ld)
            .and_then(|v| v.checked_mul(16))
            .ok_or_else(|| BackendError::Shape("matrix byte offset overflow".into()))
    }
}

// ---------------------------------------------------------------------------
// Safe CUDA Session (dispatches to dft-cuda when enabled, clean Unsupported otherwise)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
fn map_op(op: MatrixOp) -> dft_cuda::BlasOp {
    match op {
        MatrixOp::Identity => dft_cuda::BlasOp::Identity,
        MatrixOp::Adjoint => dft_cuda::BlasOp::Adjoint,
    }
}

/// Single rank-local CUDA execution session.
pub struct Session {
    #[cfg(feature = "cuda")]
    raw: dft_cuda::RawSession,
    #[cfg(not(feature = "cuda"))]
    _uninhabited: std::convert::Infallible,
}

impl Session {
    /// Construct a new CUDA session on `visible_device` with an optional hard
    /// device-memory budget cap. Returns `Err(BackendError::Unsupported(_))`
    /// when built without `--features cuda`.
    #[cfg(feature = "cuda")]
    pub fn new(
        visible_device: u32,
        memory_budget_bytes: Option<u64>,
    ) -> Result<Self, BackendError> {
        let raw = dft_cuda::RawSession::new(visible_device, memory_budget_bytes)?;
        Ok(Self { raw })
    }

    #[cfg(not(feature = "cuda"))]
    pub fn new(
        _visible_device: u32,
        _memory_budget_bytes: Option<u64>,
    ) -> Result<Self, BackendError> {
        Err(BackendError::Unsupported(
            "this binary was built without `--features cuda`; rebuild with `--features cuda` on an NVIDIA GPU host"
                .into(),
        ))
    }
}

#[cfg(not(feature = "cuda"))]
impl Session {
    fn unreachable(&self) -> ! {
        match self._uninhabited {}
    }

    pub fn provenance(&self) -> &DeviceProvenance {
        self.unreachable()
    }
    pub fn probe_info(&self) -> &CudaProbeInfo {
        self.unreachable()
    }
    pub fn counters(&self) -> BackendCounters {
        self.unreachable()
    }
    pub fn budget(&self) -> MemoryBudget {
        self.unreachable()
    }
    pub fn fft_work_size(&mut self, _dims: [usize; 3], _batch: usize) -> Result<u64, BackendError> {
        self.unreachable()
    }
    pub fn synchronize(&mut self) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn is_poisoned(&self) -> bool {
        self.unreachable()
    }
    pub fn poison(&mut self, _reason: impl Into<String>) {
        self.unreachable()
    }
    pub fn record_h_apply(&mut self) {
        self.unreachable()
    }
    pub fn record_density_call(&mut self) {
        self.unreachable()
    }
    pub fn record_pbe_spectral_call(&mut self) {
        self.unreachable()
    }
    pub fn alloc_f64(&mut self, _len: usize) -> Result<DeviceBuffer<f64>, BackendError> {
        self.unreachable()
    }
    pub fn alloc_c64(&mut self, _len: usize) -> Result<DeviceBuffer<Complex64>, BackendError> {
        self.unreachable()
    }
    pub fn alloc_u32(&mut self, _len: usize) -> Result<DeviceBuffer<u32>, BackendError> {
        self.unreachable()
    }
    pub fn upload_f64(&mut self, _host: &[f64]) -> Result<DeviceBuffer<f64>, BackendError> {
        self.unreachable()
    }
    pub fn upload_c64(
        &mut self,
        _host: &[Complex64],
    ) -> Result<DeviceBuffer<Complex64>, BackendError> {
        self.unreachable()
    }
    pub fn upload_u32(&mut self, _host: &[u32]) -> Result<DeviceBuffer<u32>, BackendError> {
        self.unreachable()
    }
    pub fn write_f64(
        &mut self,
        _dst: &mut DeviceBuffer<f64>,
        _host: &[f64],
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn write_c64(
        &mut self,
        _dst: &mut DeviceBuffer<Complex64>,
        _host: &[Complex64],
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn write_u32(
        &mut self,
        _dst: &mut DeviceBuffer<u32>,
        _host: &[u32],
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn download_f64(&mut self, _src: &DeviceBuffer<f64>) -> Result<Vec<f64>, BackendError> {
        self.unreachable()
    }
    pub fn download_f64_into(
        &mut self,
        _src: &DeviceBuffer<f64>,
        _dst: &mut [f64],
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn download_c64(
        &mut self,
        _src: &DeviceBuffer<Complex64>,
    ) -> Result<Vec<Complex64>, BackendError> {
        self.unreachable()
    }
    pub fn download_c64_into(
        &mut self,
        _src: &DeviceBuffer<Complex64>,
        _dst: &mut [Complex64],
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn zero_f64(&mut self, _dst: &mut DeviceBuffer<f64>) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn zero_c64(&mut self, _dst: &mut DeviceBuffer<Complex64>) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn alloc_matrix(
        &mut self,
        _rows: usize,
        _cols: usize,
        _capacity_cols: usize,
    ) -> Result<DeviceComplexMatrix, BackendError> {
        self.unreachable()
    }
    pub fn upload_matrix(
        &mut self,
        _host: &ComplexMatrix,
        _capacity_cols: usize,
    ) -> Result<DeviceComplexMatrix, BackendError> {
        self.unreachable()
    }
    pub fn write_matrix(
        &mut self,
        _dst: &mut DeviceComplexMatrix,
        _col_offset: usize,
        _host: &ComplexMatrix,
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn download_matrix(
        &mut self,
        _src: &DeviceComplexMatrix,
    ) -> Result<ComplexMatrix, BackendError> {
        self.unreachable()
    }
    pub fn download_matrix_view(
        &mut self,
        _src: MatrixView<'_>,
    ) -> Result<ComplexMatrix, BackendError> {
        self.unreachable()
    }
    pub fn download_matrix_into(
        &mut self,
        _src: &DeviceComplexMatrix,
        _dst: &mut ComplexMatrix,
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn zero_matrix(&mut self, _dst: &mut DeviceComplexMatrix) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn copy_columns(
        &mut self,
        _src: MatrixView<'_>,
        _dst: MatrixViewMut<'_>,
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn gather_columns(
        &mut self,
        _src: MatrixView<'_>,
        _indices: &[usize],
        _dst: MatrixViewMut<'_>,
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn fft_3d_z2z_backward(
        &mut self,
        _dims: [usize; 3],
        _batch: usize,
        _buf: &mut DeviceBuffer<Complex64>,
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn fft_3d_z2z_forward(
        &mut self,
        _dims: [usize; 3],
        _batch: usize,
        _buf: &mut DeviceBuffer<Complex64>,
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    #[allow(clippy::too_many_arguments)]
    pub fn zgemm(
        &mut self,
        _op_a: MatrixOp,
        _op_b: MatrixOp,
        _alpha: Complex64,
        _a: MatrixView<'_>,
        _b: MatrixView<'_>,
        _beta: Complex64,
        _c: MatrixViewMut<'_>,
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn permute_f64_scatter(
        &mut self,
        _src_plane: &DeviceBuffer<f64>,
        _dst_dense: &mut DeviceBuffer<f64>,
        _plane_offsets: &DeviceBuffer<u32>,
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn permute_f64_gather(
        &mut self,
        _src_dense: &DeviceBuffer<f64>,
        _dst_plane: &mut DeviceBuffer<f64>,
        _plane_offsets: &DeviceBuffer<u32>,
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn scatter_pw_to_fft_batch(
        &mut self,
        _x: MatrixView<'_>,
        _g_to_fft_linear: &DeviceBuffer<u32>,
        _fft_box: &mut DeviceBuffer<Complex64>,
        _n_grid: usize,
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn mul_real_potential_batch(
        &mut self,
        _fft_box: &mut DeviceBuffer<Complex64>,
        _tile_cols: usize,
        _v_eff_dense: &DeviceBuffer<f64>,
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    #[allow(clippy::too_many_arguments)]
    pub fn gather_fft_scale_add_kinetic_batch(
        &mut self,
        _fft_box: &DeviceBuffer<Complex64>,
        _g_to_fft_linear: &DeviceBuffer<u32>,
        _n_grid: usize,
        _inv_n: f64,
        _kinetic: &DeviceBuffer<f64>,
        _x: MatrixView<'_>,
        _out: MatrixViewMut<'_>,
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn gather_fft_scale_axpy_batch(
        &mut self,
        _fft_box: &DeviceBuffer<Complex64>,
        _g_to_fft_linear: &DeviceBuffer<u32>,
        _n_grid: usize,
        _inv_n: f64,
        _hx: MatrixViewMut<'_>,
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    #[allow(clippy::too_many_arguments)]
    pub fn apply_block_diagonal_coupling(
        &mut self,
        _u: MatrixView<'_>,
        _w: MatrixViewMut<'_>,
        _atom_offsets: &DeviceBuffer<u32>,
        _atom_counts: &DeviceBuffer<u32>,
        _d_offsets: &DeviceBuffer<u32>,
        _d_values: &DeviceBuffer<f64>,
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn accumulate_density_tile(
        &mut self,
        _fft_box: &DeviceBuffer<Complex64>,
        _weights: &DeviceBuffer<f64>,
        _tile_cols: usize,
        _volume: f64,
        _rho_dense: &mut DeviceBuffer<f64>,
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    #[allow(clippy::too_many_arguments)]
    pub fn davidson_precondition_and_norm(
        &mut self,
        _x: MatrixView<'_>,
        _hx: MatrixView<'_>,
        _diag: &DeviceBuffer<f64>,
        _eigenvalues: &[f64],
        _safe_flags: &[u32],
        _e_out: MatrixViewMut<'_>,
    ) -> Result<Vec<f64>, BackendError> {
        self.unreachable()
    }
    pub fn compact_scale_columns(
        &mut self,
        _src: MatrixView<'_>,
        _dst: MatrixViewMut<'_>,
        _src_cols: &[u32],
        _norms: &[f64],
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn col_norm_sqr(&mut self, _mat: MatrixView<'_>) -> Result<Vec<f64>, BackendError> {
        self.unreachable()
    }
    pub fn residual_norm_sqr(
        &mut self,
        _x: MatrixView<'_>,
        _hx: MatrixView<'_>,
        _evals: &[f64],
    ) -> Result<Vec<f64>, BackendError> {
        self.unreachable()
    }
    pub fn weighted_diag_expectation(
        &mut self,
        _x: MatrixView<'_>,
        _diag_f64: &DeviceBuffer<f64>,
    ) -> Result<Vec<f64>, BackendError> {
        self.unreachable()
    }
    pub fn col_real_inner_product(
        &mut self,
        _a: MatrixView<'_>,
        _b: MatrixView<'_>,
    ) -> Result<Vec<f64>, BackendError> {
        self.unreachable()
    }
    pub fn col_dot_c64(
        &mut self,
        _a: MatrixView<'_>,
        _a_col: usize,
        _b: MatrixView<'_>,
        _b_col: usize,
    ) -> Result<Complex64, BackendError> {
        self.unreachable()
    }
    pub fn col_axpy_c64(
        &mut self,
        _y: MatrixViewMut<'_>,
        _y_col: usize,
        _x: MatrixView<'_>,
        _x_col: usize,
        _alpha: Complex64,
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn check_all_finite_c64(&mut self, _mat: MatrixView<'_>) -> Result<bool, BackendError> {
        self.unreachable()
    }
    pub fn check_all_finite_f64(&mut self, _buf: &DeviceBuffer<f64>) -> Result<bool, BackendError> {
        self.unreachable()
    }
    pub fn real_to_complex(
        &mut self,
        _src: &DeviceBuffer<f64>,
        _dst: &mut DeviceBuffer<Complex64>,
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn scale_c64(
        &mut self,
        _buf: &mut DeviceBuffer<Complex64>,
        _len: usize,
        _scale: f64,
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn apply_coulomb_g(
        &mut self,
        _rho_g: &DeviceBuffer<Complex64>,
        _coulomb: &DeviceBuffer<f64>,
        _vh_g: &mut DeviceBuffer<Complex64>,
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn complex_to_real_f64(
        &mut self,
        _src: &DeviceBuffer<Complex64>,
        _dst: &mut DeviceBuffer<f64>,
    ) -> Result<f64, BackendError> {
        self.unreachable()
    }
    pub fn add_f64(
        &mut self,
        _a: &DeviceBuffer<f64>,
        _b: &DeviceBuffer<f64>,
        _out: &mut DeviceBuffer<f64>,
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn sub_f64(
        &mut self,
        _a: &DeviceBuffer<f64>,
        _b: &DeviceBuffer<f64>,
        _out: &mut DeviceBuffer<f64>,
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn add_c64(
        &mut self,
        _a: &DeviceBuffer<Complex64>,
        _b: &DeviceBuffer<Complex64>,
        _out: &mut DeviceBuffer<Complex64>,
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn screen_density_r(
        &mut self,
        _total: &DeviceBuffer<f64>,
        _threshold: f64,
        _out: &mut DeviceBuffer<Complex64>,
    ) -> Result<u64, BackendError> {
        self.unreachable()
    }
    pub fn apply_grad_multipliers_batch3(
        &mut self,
        _rho_g: &DeviceBuffer<Complex64>,
        _grad_mult: &DeviceBuffer<f64>,
        _grad_g: &mut DeviceBuffer<Complex64>,
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn form_rho_sigma(
        &mut self,
        _total: &DeviceBuffer<f64>,
        _grad_r: &DeviceBuffer<Complex64>,
        _threshold: f64,
        _rho_eff: &mut DeviceBuffer<f64>,
        _sigma: &mut DeviceBuffer<f64>,
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn form_fluxes_batch3(
        &mut self,
        _grad_r: &DeviceBuffer<Complex64>,
        _factor: &DeviceBuffer<f64>,
        _flux_c64: &mut DeviceBuffer<Complex64>,
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn accumulate_divergence_g(
        &mut self,
        _flux_g: &DeviceBuffer<Complex64>,
        _grad_mult: &DeviceBuffer<f64>,
        _inv_n: f64,
        _div_g: &mut DeviceBuffer<Complex64>,
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    #[allow(clippy::too_many_arguments)]
    pub fn finalize_pbe_potentials(
        &mut self,
        _vrho: &DeviceBuffer<f64>,
        _div_c64: &DeviceBuffer<Complex64>,
        _vh: &DeviceBuffer<f64>,
        _v_ion: &DeviceBuffer<f64>,
        _total: &DeviceBuffer<f64>,
        _threshold: f64,
        _screening: bool,
        _vxc_out: &mut DeviceBuffer<f64>,
        _hxc_out: &mut DeviceBuffer<f64>,
        _v_eff_out: &mut DeviceBuffer<f64>,
    ) -> Result<(), BackendError> {
        self.unreachable()
    }
    pub fn sum_f64(&mut self, _a: &DeviceBuffer<f64>) -> Result<f64, BackendError> {
        self.unreachable()
    }
    pub fn dot_f64(
        &mut self,
        _a: &DeviceBuffer<f64>,
        _b: &DeviceBuffer<f64>,
    ) -> Result<f64, BackendError> {
        self.unreachable()
    }
    pub fn weighted_norm_sqr_c64(
        &mut self,
        _a: &DeviceBuffer<Complex64>,
        _w: &DeviceBuffer<f64>,
    ) -> Result<f64, BackendError> {
        self.unreachable()
    }
}

#[cfg(feature = "cuda")]
impl Session {
    pub fn provenance(&self) -> &DeviceProvenance {
        self.raw.provenance()
    }

    pub fn probe_info(&self) -> &CudaProbeInfo {
        self.raw.provenance()
    }

    pub fn counters(&self) -> BackendCounters {
        self.raw.counters()
    }

    pub fn budget(&self) -> MemoryBudget {
        self.raw.budget()
    }

    pub fn fft_work_size(&mut self, dims: [usize; 3], batch: usize) -> Result<u64, BackendError> {
        self.raw.fft_work_size(dims, batch)
    }

    pub fn synchronize(&mut self) -> Result<(), BackendError> {
        self.raw.synchronize()
    }

    pub fn is_poisoned(&self) -> bool {
        self.raw.is_poisoned()
    }

    pub fn poison(&mut self, reason: impl Into<String>) {
        self.raw.poison(reason);
    }

    pub fn record_h_apply(&mut self) {
        self.raw.record_h_apply();
    }

    pub fn record_density_call(&mut self) {
        self.raw.record_density_call();
    }

    pub fn record_pbe_spectral_call(&mut self) {
        self.raw.record_pbe_spectral_call();
    }

    fn alloc_typed<T: DeviceElement>(
        &mut self,
        len: usize,
    ) -> Result<DeviceBuffer<T>, BackendError> {
        let bytes = len
            .checked_mul(T::ELEM_BYTES)
            .ok_or_else(|| BackendError::Shape(format!("alloc_{} byte overflow", T::TYPE_LABEL)))?;
        let raw = self.raw.alloc_bytes(bytes, T::TYPE_LABEL)?;
        Ok(DeviceBuffer {
            raw,
            len,
            _marker: PhantomData,
        })
    }

    pub fn alloc_f64(&mut self, len: usize) -> Result<DeviceBuffer<f64>, BackendError> {
        self.alloc_typed(len)
    }

    pub fn alloc_c64(&mut self, len: usize) -> Result<DeviceBuffer<Complex64>, BackendError> {
        self.alloc_typed(len)
    }

    pub fn alloc_u32(&mut self, len: usize) -> Result<DeviceBuffer<u32>, BackendError> {
        self.alloc_typed(len)
    }

    pub fn upload_f64(&mut self, host: &[f64]) -> Result<DeviceBuffer<f64>, BackendError> {
        let mut buf = self.alloc_f64(host.len())?;
        self.raw.upload_f64(&mut buf.raw, 0, host)?;
        Ok(buf)
    }

    pub fn upload_c64(
        &mut self,
        host: &[Complex64],
    ) -> Result<DeviceBuffer<Complex64>, BackendError> {
        let mut buf = self.alloc_c64(host.len())?;
        self.raw.upload_c64(&mut buf.raw, 0, host)?;
        Ok(buf)
    }

    pub fn upload_u32(&mut self, host: &[u32]) -> Result<DeviceBuffer<u32>, BackendError> {
        let mut buf = self.alloc_u32(host.len())?;
        self.raw.upload_u32(&mut buf.raw, 0, host)?;
        Ok(buf)
    }

    pub fn write_f64(
        &mut self,
        dst: &mut DeviceBuffer<f64>,
        host: &[f64],
    ) -> Result<(), BackendError> {
        if host.len() != dst.len {
            return Err(BackendError::Shape(format!(
                "write_f64 length mismatch: host {} != device {}",
                host.len(),
                dst.len
            )));
        }
        self.raw.upload_f64(&mut dst.raw, 0, host)
    }

    pub fn write_c64(
        &mut self,
        dst: &mut DeviceBuffer<Complex64>,
        host: &[Complex64],
    ) -> Result<(), BackendError> {
        if host.len() != dst.len {
            return Err(BackendError::Shape(format!(
                "write_c64 length mismatch: host {} != device {}",
                host.len(),
                dst.len
            )));
        }
        self.raw.upload_c64(&mut dst.raw, 0, host)
    }

    pub fn write_u32(
        &mut self,
        dst: &mut DeviceBuffer<u32>,
        host: &[u32],
    ) -> Result<(), BackendError> {
        if host.len() != dst.len {
            return Err(BackendError::Shape(format!(
                "write_u32 length mismatch: host {} != device {}",
                host.len(),
                dst.len
            )));
        }
        self.raw.upload_u32(&mut dst.raw, 0, host)
    }

    pub fn download_f64(&mut self, src: &DeviceBuffer<f64>) -> Result<Vec<f64>, BackendError> {
        let mut out = vec![0.0; src.len];
        self.raw.download_f64(&src.raw, 0, &mut out)?;
        Ok(out)
    }

    pub fn download_f64_into(
        &mut self,
        src: &DeviceBuffer<f64>,
        dst: &mut [f64],
    ) -> Result<(), BackendError> {
        if dst.len() != src.len {
            return Err(BackendError::Shape(format!(
                "download_f64_into length mismatch: dst {} != device {}",
                dst.len(),
                src.len
            )));
        }
        self.raw.download_f64(&src.raw, 0, dst)
    }

    pub fn download_c64(
        &mut self,
        src: &DeviceBuffer<Complex64>,
    ) -> Result<Vec<Complex64>, BackendError> {
        let mut out = vec![Complex64::default(); src.len];
        self.raw.download_c64(&src.raw, 0, &mut out)?;
        Ok(out)
    }

    pub fn download_c64_into(
        &mut self,
        src: &DeviceBuffer<Complex64>,
        dst: &mut [Complex64],
    ) -> Result<(), BackendError> {
        if dst.len() != src.len {
            return Err(BackendError::Shape(format!(
                "download_c64_into length mismatch: dst {} != device {}",
                dst.len(),
                src.len
            )));
        }
        self.raw.download_c64(&src.raw, 0, dst)
    }

    pub fn zero_f64(&mut self, dst: &mut DeviceBuffer<f64>) -> Result<(), BackendError> {
        let byte_len = dst.byte_len();
        self.raw.zero_bytes(&mut dst.raw, 0, byte_len)
    }

    pub fn zero_c64(&mut self, dst: &mut DeviceBuffer<Complex64>) -> Result<(), BackendError> {
        let byte_len = dst.byte_len();
        self.raw.zero_bytes(&mut dst.raw, 0, byte_len)
    }

    pub fn alloc_matrix(
        &mut self,
        rows: usize,
        cols: usize,
        capacity_cols: usize,
    ) -> Result<DeviceComplexMatrix, BackendError> {
        if cols > capacity_cols {
            return Err(BackendError::Shape(format!(
                "alloc_matrix cols {cols} > capacity_cols {capacity_cols}"
            )));
        }
        let ld = rows;
        let elems = ld
            .checked_mul(capacity_cols)
            .ok_or_else(|| BackendError::Shape("alloc_matrix element count overflow".into()))?;
        let buf = self.alloc_c64(elems)?;
        Ok(DeviceComplexMatrix {
            buf,
            rows,
            cols,
            ld,
            capacity_cols,
        })
    }

    pub fn upload_matrix(
        &mut self,
        host: &ComplexMatrix,
        capacity_cols: usize,
    ) -> Result<DeviceComplexMatrix, BackendError> {
        let cap = capacity_cols.max(host.cols());
        let mut mat = self.alloc_matrix(host.rows(), host.cols(), cap)?;
        if host.rows() > 0 && host.cols() > 0 {
            self.raw.upload_c64(&mut mat.buf.raw, 0, host.as_slice())?;
        }
        Ok(mat)
    }

    pub fn write_matrix(
        &mut self,
        dst: &mut DeviceComplexMatrix,
        col_offset: usize,
        host: &ComplexMatrix,
    ) -> Result<(), BackendError> {
        if host.rows() != dst.rows {
            return Err(BackendError::Shape(format!(
                "write_matrix rows mismatch: host {} != device {}",
                host.rows(),
                dst.rows
            )));
        }
        let end = col_offset
            .checked_add(host.cols())
            .ok_or_else(|| BackendError::Shape("write_matrix col_offset overflow".into()))?;
        if end > dst.capacity_cols {
            return Err(BackendError::Shape(format!(
                "write_matrix cols {col_offset}..{end} exceeds capacity_cols {}",
                dst.capacity_cols
            )));
        }
        if host.rows() == 0 || host.cols() == 0 {
            return Ok(());
        }
        if dst.ld == dst.rows {
            let elem_off = col_offset
                .checked_mul(dst.ld)
                .ok_or_else(|| BackendError::Shape("write_matrix offset overflow".into()))?;
            self.raw
                .upload_c64(&mut dst.buf.raw, elem_off, host.as_slice())
        } else {
            for j in 0..host.cols() {
                let elem_off = (col_offset + j) * dst.ld;
                self.raw
                    .upload_c64(&mut dst.buf.raw, elem_off, host.column(j))?;
            }
            Ok(())
        }
    }

    pub fn download_matrix(
        &mut self,
        src: &DeviceComplexMatrix,
    ) -> Result<ComplexMatrix, BackendError> {
        self.download_matrix_view(src.view())
    }

    pub fn download_matrix_view(
        &mut self,
        src: MatrixView<'_>,
    ) -> Result<ComplexMatrix, BackendError> {
        let mut out = ComplexMatrix::zeros(src.rows, src.cols)
            .map_err(|e| BackendError::Shape(format!("ComplexMatrix alloc failed: {e}")))?;
        if src.rows == 0 || src.cols == 0 {
            return Ok(out);
        }
        if src.ld == src.rows {
            let elem_off = src
                .col_offset
                .checked_mul(src.ld)
                .ok_or_else(|| BackendError::Shape("download_matrix offset overflow".into()))?;
            self.raw
                .download_c64(&src.buf.raw, elem_off, out.as_mut_slice())?;
        } else {
            for j in 0..src.cols {
                let elem_off = (src.col_offset + j) * src.ld;
                self.raw
                    .download_c64(&src.buf.raw, elem_off, out.column_mut(j))?;
            }
        }
        Ok(out)
    }

    pub fn download_matrix_into(
        &mut self,
        src: &DeviceComplexMatrix,
        dst: &mut ComplexMatrix,
    ) -> Result<(), BackendError> {
        if dst.rows() != src.rows || dst.cols() != src.cols {
            return Err(BackendError::Shape(format!(
                "download_matrix_into shape mismatch: dst {}x{} != src {}x{}",
                dst.rows(),
                dst.cols(),
                src.rows,
                src.cols
            )));
        }
        if src.rows == 0 || src.cols == 0 {
            return Ok(());
        }
        if src.ld == src.rows {
            self.raw.download_c64(&src.buf.raw, 0, dst.as_mut_slice())
        } else {
            for j in 0..src.cols {
                self.raw
                    .download_c64(&src.buf.raw, j * src.ld, dst.column_mut(j))?;
            }
            Ok(())
        }
    }

    pub fn zero_matrix(&mut self, dst: &mut DeviceComplexMatrix) -> Result<(), BackendError> {
        let bytes = dst
            .ld
            .checked_mul(dst.cols)
            .and_then(|v| v.checked_mul(16))
            .ok_or_else(|| BackendError::Shape("zero_matrix byte overflow".into()))?;
        self.raw.zero_bytes(&mut dst.buf.raw, 0, bytes)
    }

    pub fn copy_columns(
        &mut self,
        src: MatrixView<'_>,
        dst: MatrixViewMut<'_>,
    ) -> Result<(), BackendError> {
        if src.rows != dst.rows || src.cols != dst.cols {
            return Err(BackendError::Shape(format!(
                "copy_columns shape mismatch: src {}x{} != dst {}x{}",
                src.rows, src.cols, dst.rows, dst.cols
            )));
        }
        let s_off = src.byte_offset()?;
        let d_off = dst.byte_offset()?;
        self.raw.copy_columns_c64(
            &src.buf.raw,
            s_off,
            src.ld,
            &mut dst.buf.raw,
            d_off,
            dst.ld,
            src.rows,
            src.cols,
        )
    }

    pub fn gather_columns(
        &mut self,
        src: MatrixView<'_>,
        indices: &[usize],
        dst: MatrixViewMut<'_>,
    ) -> Result<(), BackendError> {
        if src.rows != dst.rows || dst.cols != indices.len() {
            return Err(BackendError::Shape(format!(
                "gather_columns mismatch: src {}x{}, indices {}, dst {}x{}",
                src.rows,
                src.cols,
                indices.len(),
                dst.rows,
                dst.cols
            )));
        }
        let mut idx_u32 = Vec::with_capacity(indices.len());
        for &c in indices {
            if c >= src.cols {
                return Err(BackendError::Shape(format!(
                    "gather_columns index {c} >= src.cols {}",
                    src.cols
                )));
            }
            let v = u32::try_from(c)
                .map_err(|_| BackendError::Shape("gather_columns index exceeds u32".into()))?;
            idx_u32.push(v);
        }
        let s_off = src.byte_offset()?;
        let d_off = dst.byte_offset()?;
        self.raw.gather_columns_c64(
            &src.buf.raw,
            s_off,
            src.ld,
            &idx_u32,
            &mut dst.buf.raw,
            d_off,
            dst.ld,
            src.rows,
        )
    }

    // -----------------------------------------------------------------------
    // 3D Z2Z FFT & cuBLAS ZGEMM
    // -----------------------------------------------------------------------

    pub fn fft_3d_z2z_backward(
        &mut self,
        dims: [usize; 3],
        batch: usize,
        buf: &mut DeviceBuffer<Complex64>,
    ) -> Result<(), BackendError> {
        self.raw.fft_3d_z2z(dims, batch, &mut buf.raw, true)
    }

    pub fn fft_3d_z2z_forward(
        &mut self,
        dims: [usize; 3],
        batch: usize,
        buf: &mut DeviceBuffer<Complex64>,
    ) -> Result<(), BackendError> {
        self.raw.fft_3d_z2z(dims, batch, &mut buf.raw, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn zgemm(
        &mut self,
        op_a: MatrixOp,
        op_b: MatrixOp,
        alpha: Complex64,
        a: MatrixView<'_>,
        b: MatrixView<'_>,
        beta: Complex64,
        c: MatrixViewMut<'_>,
    ) -> Result<(), BackendError> {
        let (m, k_a) = match op_a {
            MatrixOp::Identity => (a.rows, a.cols),
            MatrixOp::Adjoint => (a.cols, a.rows),
        };
        let (k_b, n) = match op_b {
            MatrixOp::Identity => (b.rows, b.cols),
            MatrixOp::Adjoint => (b.cols, b.rows),
        };
        if k_a != k_b || m != c.rows || n != c.cols {
            return Err(BackendError::Shape(format!(
                "zgemm shape mismatch: op(A) is {m}x{k_a}, op(B) is {k_b}x{n}, C is {}x{}",
                c.rows, c.cols
            )));
        }
        let a_off = a.byte_offset()?;
        let b_off = b.byte_offset()?;
        let c_off = c.byte_offset()?;
        self.raw.zgemm(
            map_op(op_a),
            map_op(op_b),
            m,
            n,
            k_a,
            alpha,
            &a.buf.raw,
            a_off,
            a.ld,
            &b.buf.raw,
            b_off,
            b.ld,
            beta,
            &mut c.buf.raw,
            c_off,
            c.ld,
        )
    }

    // -----------------------------------------------------------------------
    // FP64 Kernels (frozen #333 contract)
    // -----------------------------------------------------------------------

    pub fn permute_f64_scatter(
        &mut self,
        src_plane: &DeviceBuffer<f64>,
        dst_dense: &mut DeviceBuffer<f64>,
        plane_offsets: &DeviceBuffer<u32>,
    ) -> Result<(), BackendError> {
        if src_plane.len != plane_offsets.len || dst_dense.len < src_plane.len {
            return Err(BackendError::Shape(format!(
                "permute_f64_scatter len mismatch: src={}, offsets={}, dst={}",
                src_plane.len, plane_offsets.len, dst_dense.len
            )));
        }
        self.raw.permute_f64_scatter(
            &src_plane.raw,
            &mut dst_dense.raw,
            &plane_offsets.raw,
            src_plane.len,
        )
    }

    pub fn permute_f64_gather(
        &mut self,
        src_dense: &DeviceBuffer<f64>,
        dst_plane: &mut DeviceBuffer<f64>,
        plane_offsets: &DeviceBuffer<u32>,
    ) -> Result<(), BackendError> {
        if dst_plane.len != plane_offsets.len || src_dense.len < dst_plane.len {
            return Err(BackendError::Shape(format!(
                "permute_f64_gather len mismatch: src={}, offsets={}, dst={}",
                src_dense.len, plane_offsets.len, dst_plane.len
            )));
        }
        self.raw.permute_f64_gather(
            &src_dense.raw,
            &mut dst_plane.raw,
            &plane_offsets.raw,
            dst_plane.len,
        )
    }

    pub fn scatter_pw_to_fft_batch(
        &mut self,
        x: MatrixView<'_>,
        g_to_fft_linear: &DeviceBuffer<u32>,
        fft_box: &mut DeviceBuffer<Complex64>,
        n_grid: usize,
    ) -> Result<(), BackendError> {
        if g_to_fft_linear.len != x.rows {
            return Err(BackendError::Shape(format!(
                "scatter_pw_to_fft_batch g_to_fft len {} != x.rows {}",
                g_to_fft_linear.len, x.rows
            )));
        }
        let needed = n_grid
            .checked_mul(x.cols)
            .ok_or_else(|| BackendError::Shape("fft_box capacity overflow".into()))?;
        if fft_box.len < needed {
            return Err(BackendError::Shape(format!(
                "scatter_pw_to_fft_batch fft_box len {} < n_grid*cols ({needed})",
                fft_box.len
            )));
        }
        let x_off = x.byte_offset()?;
        self.raw.scatter_pw_to_fft_batch(
            &x.buf.raw,
            x_off,
            x.ld,
            x.rows,
            x.cols,
            &g_to_fft_linear.raw,
            &mut fft_box.raw,
            n_grid,
        )
    }

    pub fn mul_real_potential_batch(
        &mut self,
        fft_box: &mut DeviceBuffer<Complex64>,
        tile_cols: usize,
        v_eff_dense: &DeviceBuffer<f64>,
    ) -> Result<(), BackendError> {
        let n_grid = v_eff_dense.len;
        let needed = n_grid
            .checked_mul(tile_cols)
            .ok_or_else(|| BackendError::Shape("mul_real_potential_batch overflow".into()))?;
        if fft_box.len < needed {
            return Err(BackendError::Shape(format!(
                "mul_real_potential_batch fft_box len {} < n_grid*tile_cols ({needed})",
                fft_box.len
            )));
        }
        self.raw
            .mul_real_potential_batch(&mut fft_box.raw, n_grid, tile_cols, &v_eff_dense.raw)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gather_fft_scale_add_kinetic_batch(
        &mut self,
        fft_box: &DeviceBuffer<Complex64>,
        g_to_fft_linear: &DeviceBuffer<u32>,
        n_grid: usize,
        inv_n: f64,
        kinetic: &DeviceBuffer<f64>,
        x: MatrixView<'_>,
        out: MatrixViewMut<'_>,
    ) -> Result<(), BackendError> {
        if x.rows != out.rows
            || x.cols != out.cols
            || g_to_fft_linear.len != x.rows
            || kinetic.len != x.rows
        {
            return Err(BackendError::Shape(format!(
                "gather_fft_scale_add_kinetic_batch mismatch: x={}x{}, out={}x{}, map={}, kin={}",
                x.rows, x.cols, out.rows, out.cols, g_to_fft_linear.len, kinetic.len
            )));
        }
        let needed = n_grid
            .checked_mul(x.cols)
            .ok_or_else(|| BackendError::Shape("gather_kin fft_box overflow".into()))?;
        if fft_box.len < needed {
            return Err(BackendError::Shape(format!(
                "gather_kin fft_box len {} < needed {needed}",
                fft_box.len
            )));
        }
        let x_off = x.byte_offset()?;
        let out_off = out.byte_offset()?;
        self.raw.gather_fft_scale_add_kinetic_batch(
            &fft_box.raw,
            n_grid,
            &g_to_fft_linear.raw,
            inv_n,
            &kinetic.raw,
            &x.buf.raw,
            x_off,
            x.ld,
            &mut out.buf.raw,
            out_off,
            out.ld,
            x.rows,
            x.cols,
        )
    }

    pub fn gather_fft_scale_axpy_batch(
        &mut self,
        fft_box: &DeviceBuffer<Complex64>,
        g_to_fft_linear: &DeviceBuffer<u32>,
        n_grid: usize,
        inv_n: f64,
        hx: MatrixViewMut<'_>,
    ) -> Result<(), BackendError> {
        if g_to_fft_linear.len != hx.rows {
            return Err(BackendError::Shape(format!(
                "gather_fft_scale_axpy_batch map len {} != hx.rows {}",
                g_to_fft_linear.len, hx.rows
            )));
        }
        let needed = n_grid
            .checked_mul(hx.cols)
            .ok_or_else(|| BackendError::Shape("gather_axpy fft_box overflow".into()))?;
        if fft_box.len < needed {
            return Err(BackendError::Shape(format!(
                "gather_axpy fft_box len {} < needed {needed}",
                fft_box.len
            )));
        }
        let hx_off = hx.byte_offset()?;
        self.raw.gather_fft_scale_axpy_batch(
            &fft_box.raw,
            n_grid,
            &g_to_fft_linear.raw,
            inv_n,
            &mut hx.buf.raw,
            hx_off,
            hx.ld,
            hx.rows,
            hx.cols,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_block_diagonal_coupling(
        &mut self,
        u: MatrixView<'_>,
        w: MatrixViewMut<'_>,
        atom_offsets: &DeviceBuffer<u32>,
        atom_counts: &DeviceBuffer<u32>,
        d_offsets: &DeviceBuffer<u32>,
        d_values: &DeviceBuffer<f64>,
    ) -> Result<(), BackendError> {
        if u.rows != w.rows || u.cols != w.cols {
            return Err(BackendError::Shape(format!(
                "apply_block_diagonal_coupling u={}x{} != w={}x{}",
                u.rows, u.cols, w.rows, w.cols
            )));
        }
        let num_atoms = atom_offsets.len;
        if atom_counts.len != num_atoms || d_offsets.len != num_atoms {
            return Err(BackendError::Shape(format!(
                "apply_block_diagonal_coupling atom metadata len mismatch: {}, {}, {}",
                atom_offsets.len, atom_counts.len, d_offsets.len
            )));
        }
        let u_off = u.byte_offset()?;
        let w_off = w.byte_offset()?;
        self.raw.apply_block_diagonal_coupling(
            &u.buf.raw,
            u_off,
            u.ld,
            &mut w.buf.raw,
            w_off,
            w.ld,
            u.cols,
            &atom_offsets.raw,
            &atom_counts.raw,
            &d_offsets.raw,
            &d_values.raw,
            num_atoms,
        )
    }

    pub fn accumulate_density_tile(
        &mut self,
        fft_box: &DeviceBuffer<Complex64>,
        weights: &DeviceBuffer<f64>,
        tile_cols: usize,
        volume: f64,
        rho_dense: &mut DeviceBuffer<f64>,
    ) -> Result<(), BackendError> {
        let n_grid = rho_dense.len;
        if weights.len < tile_cols {
            return Err(BackendError::Shape(format!(
                "accumulate_density_tile weights len {} < tile_cols {tile_cols}",
                weights.len
            )));
        }
        let needed = n_grid
            .checked_mul(tile_cols)
            .ok_or_else(|| BackendError::Shape("accumulate_density_tile overflow".into()))?;
        if fft_box.len < needed {
            return Err(BackendError::Shape(format!(
                "accumulate_density_tile fft_box len {} < needed {needed}",
                fft_box.len
            )));
        }
        self.raw.accumulate_density_tile(
            &fft_box.raw,
            n_grid,
            &weights.raw,
            tile_cols,
            volume,
            &mut rho_dense.raw,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn davidson_precondition_and_norm(
        &mut self,
        x: MatrixView<'_>,
        hx: MatrixView<'_>,
        diag: &DeviceBuffer<f64>,
        eigenvalues: &[f64],
        safe_flags: &[u32],
        e_out: MatrixViewMut<'_>,
    ) -> Result<Vec<f64>, BackendError> {
        if x.rows != hx.rows
            || x.cols != hx.cols
            || x.rows != e_out.rows
            || x.cols != e_out.cols
            || diag.len != x.rows
            || eigenvalues.len() != x.cols
            || safe_flags.len() != x.cols
        {
            return Err(BackendError::Shape(format!(
                "davidson_precondition_and_norm shape mismatch: x={}x{}, hx={}x{}, e={}x{}, diag={}, evals={}, flags={}",
                x.rows,
                x.cols,
                hx.rows,
                hx.cols,
                e_out.rows,
                e_out.cols,
                diag.len,
                eigenvalues.len(),
                safe_flags.len()
            )));
        }
        let x_off = x.byte_offset()?;
        let hx_off = hx.byte_offset()?;
        let e_off = e_out.byte_offset()?;
        self.raw.davidson_precondition_and_norm(
            &x.buf.raw,
            x_off,
            x.ld,
            &hx.buf.raw,
            hx_off,
            hx.ld,
            &diag.raw,
            eigenvalues,
            safe_flags,
            &mut e_out.buf.raw,
            e_off,
            e_out.ld,
            x.rows,
        )
    }

    pub fn compact_scale_columns(
        &mut self,
        src: MatrixView<'_>,
        dst: MatrixViewMut<'_>,
        src_cols: &[u32],
        norms: &[f64],
    ) -> Result<(), BackendError> {
        if src.rows != dst.rows || dst.cols != src_cols.len() || norms.len() != src_cols.len() {
            return Err(BackendError::Shape(format!(
                "compact_scale_columns mismatch: src={}x{}, dst={}x{}, src_cols={}, norms={}",
                src.rows,
                src.cols,
                dst.rows,
                dst.cols,
                src_cols.len(),
                norms.len()
            )));
        }
        for &c in src_cols {
            if (c as usize) >= src.cols {
                return Err(BackendError::Shape(format!(
                    "compact_scale_columns col {c} >= src.cols {}",
                    src.cols
                )));
            }
        }
        let s_off = src.byte_offset()?;
        let d_off = dst.byte_offset()?;
        self.raw.compact_scale_columns_c64(
            &src.buf.raw,
            s_off,
            src.ld,
            &mut dst.buf.raw,
            d_off,
            dst.ld,
            src_cols,
            norms,
            src.rows,
        )
    }

    pub fn col_norm_sqr(&mut self, mat: MatrixView<'_>) -> Result<Vec<f64>, BackendError> {
        let off = mat.byte_offset()?;
        self.raw
            .col_norm_sqr(&mat.buf.raw, off, mat.ld, mat.rows, mat.cols)
    }

    pub fn residual_norm_sqr(
        &mut self,
        x: MatrixView<'_>,
        hx: MatrixView<'_>,
        evals: &[f64],
    ) -> Result<Vec<f64>, BackendError> {
        if x.rows != hx.rows || x.cols != hx.cols || evals.len() != x.cols {
            return Err(BackendError::Shape(format!(
                "residual_norm_sqr mismatch: x={}x{}, hx={}x{}, evals={}",
                x.rows,
                x.cols,
                hx.rows,
                hx.cols,
                evals.len()
            )));
        }
        let x_off = x.byte_offset()?;
        let hx_off = hx.byte_offset()?;
        self.raw.residual_norm_sqr(
            &x.buf.raw,
            x_off,
            x.ld,
            &hx.buf.raw,
            hx_off,
            hx.ld,
            evals,
            x.rows,
        )
    }

    pub fn weighted_diag_expectation(
        &mut self,
        x: MatrixView<'_>,
        diag_f64: &DeviceBuffer<f64>,
    ) -> Result<Vec<f64>, BackendError> {
        if diag_f64.len != x.rows {
            return Err(BackendError::Shape(format!(
                "weighted_diag_expectation diag len {} != x.rows {}",
                diag_f64.len, x.rows
            )));
        }
        let x_off = x.byte_offset()?;
        self.raw
            .weighted_diag_expectation(&x.buf.raw, x_off, x.ld, &diag_f64.raw, x.rows, x.cols)
    }

    pub fn col_real_inner_product(
        &mut self,
        a: MatrixView<'_>,
        b: MatrixView<'_>,
    ) -> Result<Vec<f64>, BackendError> {
        if a.rows != b.rows || a.cols != b.cols {
            return Err(BackendError::Shape(format!(
                "col_real_inner_product mismatch: a={}x{}, b={}x{}",
                a.rows, a.cols, b.rows, b.cols
            )));
        }
        let a_off = a.byte_offset()?;
        let b_off = b.byte_offset()?;
        self.raw.col_real_inner_product(
            &a.buf.raw, a_off, a.ld, &b.buf.raw, b_off, b.ld, a.rows, a.cols,
        )
    }

    pub fn col_dot_c64(
        &mut self,
        a: MatrixView<'_>,
        a_col: usize,
        b: MatrixView<'_>,
        b_col: usize,
    ) -> Result<Complex64, BackendError> {
        if a.rows != b.rows || a_col >= a.cols || b_col >= b.cols {
            return Err(BackendError::Shape(format!(
                "col_dot_c64 mismatch: a={}x{} col {a_col}, b={}x{} col {b_col}",
                a.rows, a.cols, b.rows, b.cols
            )));
        }
        let a_off = (a.col_offset + a_col)
            .checked_mul(a.ld)
            .and_then(|v| v.checked_mul(16))
            .ok_or_else(|| BackendError::Shape("col_dot_c64 offset overflow".into()))?;
        let b_off = (b.col_offset + b_col)
            .checked_mul(b.ld)
            .and_then(|v| v.checked_mul(16))
            .ok_or_else(|| BackendError::Shape("col_dot_c64 offset overflow".into()))?;
        self.raw
            .col_dot_c64(&a.buf.raw, a_off, &b.buf.raw, b_off, a.rows)
    }

    pub fn col_axpy_c64(
        &mut self,
        y: MatrixViewMut<'_>,
        y_col: usize,
        x: MatrixView<'_>,
        x_col: usize,
        alpha: Complex64,
    ) -> Result<(), BackendError> {
        if y.rows != x.rows || y_col >= y.cols || x_col >= x.cols {
            return Err(BackendError::Shape(format!(
                "col_axpy_c64 mismatch: y={}x{} col {y_col}, x={}x{} col {x_col}",
                y.rows, y.cols, x.rows, x.cols
            )));
        }
        let y_off = (y.col_offset + y_col)
            .checked_mul(y.ld)
            .and_then(|v| v.checked_mul(16))
            .ok_or_else(|| BackendError::Shape("col_axpy_c64 offset overflow".into()))?;
        let x_off = (x.col_offset + x_col)
            .checked_mul(x.ld)
            .and_then(|v| v.checked_mul(16))
            .ok_or_else(|| BackendError::Shape("col_axpy_c64 offset overflow".into()))?;
        self.raw
            .col_axpy_c64(&mut y.buf.raw, y_off, &x.buf.raw, x_off, alpha, y.rows)
    }

    pub fn check_all_finite_c64(&mut self, mat: MatrixView<'_>) -> Result<bool, BackendError> {
        let off = mat.byte_offset()?;
        self.raw
            .check_all_finite_c64(&mat.buf.raw, off, mat.ld, mat.rows, mat.cols)
    }

    pub fn check_all_finite_f64(&mut self, buf: &DeviceBuffer<f64>) -> Result<bool, BackendError> {
        self.raw.check_all_finite_f64(&buf.raw, buf.len)
    }

    // -----------------------------------------------------------------------
    // Spectral PBE & Hartree kernels
    // -----------------------------------------------------------------------

    pub fn real_to_complex(
        &mut self,
        src: &DeviceBuffer<f64>,
        dst: &mut DeviceBuffer<Complex64>,
    ) -> Result<(), BackendError> {
        if src.len != dst.len {
            return Err(BackendError::Shape(format!(
                "real_to_complex len mismatch: {} != {}",
                src.len, dst.len
            )));
        }
        self.raw.real_to_complex(&src.raw, &mut dst.raw, src.len)
    }

    pub fn scale_c64(
        &mut self,
        buf: &mut DeviceBuffer<Complex64>,
        len: usize,
        scale: f64,
    ) -> Result<(), BackendError> {
        if len > buf.len {
            return Err(BackendError::Shape(format!(
                "scale_c64 len {len} > buf.len {}",
                buf.len
            )));
        }
        self.raw.scale_c64(&mut buf.raw, len, scale)
    }

    pub fn apply_coulomb_g(
        &mut self,
        rho_g: &DeviceBuffer<Complex64>,
        coulomb: &DeviceBuffer<f64>,
        vh_g: &mut DeviceBuffer<Complex64>,
    ) -> Result<(), BackendError> {
        if rho_g.len != coulomb.len || rho_g.len != vh_g.len {
            return Err(BackendError::Shape(format!(
                "apply_coulomb_g len mismatch: rho_g={}, coulomb={}, vh_g={}",
                rho_g.len, coulomb.len, vh_g.len
            )));
        }
        self.raw
            .apply_coulomb_g(&rho_g.raw, &coulomb.raw, &mut vh_g.raw, rho_g.len)
    }

    pub fn complex_to_real_f64(
        &mut self,
        src: &DeviceBuffer<Complex64>,
        dst: &mut DeviceBuffer<f64>,
    ) -> Result<f64, BackendError> {
        if src.len != dst.len {
            return Err(BackendError::Shape(format!(
                "complex_to_real_f64 len mismatch: {} != {}",
                src.len, dst.len
            )));
        }
        self.raw
            .complex_to_real_f64(&src.raw, &mut dst.raw, src.len)
    }

    pub fn add_f64(
        &mut self,
        a: &DeviceBuffer<f64>,
        b: &DeviceBuffer<f64>,
        out: &mut DeviceBuffer<f64>,
    ) -> Result<(), BackendError> {
        if a.len != b.len || a.len != out.len {
            return Err(BackendError::Shape(format!(
                "add_f64 len mismatch: {}, {}, {}",
                a.len, b.len, out.len
            )));
        }
        self.raw.add_f64(&a.raw, &b.raw, &mut out.raw, a.len)
    }

    pub fn sub_f64(
        &mut self,
        a: &DeviceBuffer<f64>,
        b: &DeviceBuffer<f64>,
        out: &mut DeviceBuffer<f64>,
    ) -> Result<(), BackendError> {
        if a.len != b.len || a.len != out.len {
            return Err(BackendError::Shape(format!(
                "sub_f64 len mismatch: {}, {}, {}",
                a.len, b.len, out.len
            )));
        }
        self.raw.sub_f64(&a.raw, &b.raw, &mut out.raw, a.len)
    }

    pub fn add_c64(
        &mut self,
        a: &DeviceBuffer<Complex64>,
        b: &DeviceBuffer<Complex64>,
        out: &mut DeviceBuffer<Complex64>,
    ) -> Result<(), BackendError> {
        if a.len != b.len || a.len != out.len {
            return Err(BackendError::Shape(format!(
                "add_c64 len mismatch: {}, {}, {}",
                a.len, b.len, out.len
            )));
        }
        self.raw.add_c64(&a.raw, &b.raw, &mut out.raw, a.len)
    }

    pub fn screen_density_r(
        &mut self,
        total: &DeviceBuffer<f64>,
        threshold: f64,
        out: &mut DeviceBuffer<Complex64>,
    ) -> Result<u64, BackendError> {
        if total.len != out.len {
            return Err(BackendError::Shape(format!(
                "screen_density_r len mismatch: {} != {}",
                total.len, out.len
            )));
        }
        self.raw
            .screen_density_r(&total.raw, threshold, &mut out.raw, total.len)
    }

    pub fn apply_grad_multipliers_batch3(
        &mut self,
        rho_g: &DeviceBuffer<Complex64>,
        grad_mult: &DeviceBuffer<f64>,
        grad_g: &mut DeviceBuffer<Complex64>,
    ) -> Result<(), BackendError> {
        let n = rho_g.len;
        if grad_mult.len != 3 * n || grad_g.len != 3 * n {
            return Err(BackendError::Shape(format!(
                "apply_grad_multipliers_batch3 mismatch: n={n}, mult={}, grad_g={}",
                grad_mult.len, grad_g.len
            )));
        }
        self.raw
            .apply_grad_multipliers_batch3(&rho_g.raw, &grad_mult.raw, &mut grad_g.raw, n)
    }

    pub fn form_rho_sigma(
        &mut self,
        total: &DeviceBuffer<f64>,
        grad_r: &DeviceBuffer<Complex64>,
        threshold: f64,
        rho_eff: &mut DeviceBuffer<f64>,
        sigma: &mut DeviceBuffer<f64>,
    ) -> Result<(), BackendError> {
        let n = total.len;
        if grad_r.len != 3 * n || rho_eff.len != n || sigma.len != n {
            return Err(BackendError::Shape(format!(
                "form_rho_sigma mismatch: n={n}, grad_r={}, rho_eff={}, sigma={}",
                grad_r.len, rho_eff.len, sigma.len
            )));
        }
        self.raw.form_rho_sigma(
            &total.raw,
            &grad_r.raw,
            n,
            threshold,
            &mut rho_eff.raw,
            &mut sigma.raw,
        )
    }

    pub fn form_fluxes_batch3(
        &mut self,
        grad_r: &DeviceBuffer<Complex64>,
        factor: &DeviceBuffer<f64>,
        flux_c64: &mut DeviceBuffer<Complex64>,
    ) -> Result<(), BackendError> {
        let n = factor.len;
        if grad_r.len != 3 * n || flux_c64.len != 3 * n {
            return Err(BackendError::Shape(format!(
                "form_fluxes_batch3 mismatch: n={n}, grad_r={}, flux={}",
                grad_r.len, flux_c64.len
            )));
        }
        self.raw
            .form_fluxes_batch3(&grad_r.raw, &factor.raw, &mut flux_c64.raw, n)
    }

    pub fn accumulate_divergence_g(
        &mut self,
        flux_g: &DeviceBuffer<Complex64>,
        grad_mult: &DeviceBuffer<f64>,
        inv_n: f64,
        div_g: &mut DeviceBuffer<Complex64>,
    ) -> Result<(), BackendError> {
        let n = div_g.len;
        if flux_g.len != 3 * n || grad_mult.len != 3 * n {
            return Err(BackendError::Shape(format!(
                "accumulate_divergence_g mismatch: n={n}, flux_g={}, mult={}",
                flux_g.len, grad_mult.len
            )));
        }
        self.raw
            .accumulate_divergence_g(&flux_g.raw, &grad_mult.raw, inv_n, &mut div_g.raw, n)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn finalize_pbe_potentials(
        &mut self,
        vrho: &DeviceBuffer<f64>,
        div_c64: &DeviceBuffer<Complex64>,
        vh: &DeviceBuffer<f64>,
        v_ion: &DeviceBuffer<f64>,
        total: &DeviceBuffer<f64>,
        threshold: f64,
        screening: bool,
        vxc_out: &mut DeviceBuffer<f64>,
        hxc_out: &mut DeviceBuffer<f64>,
        v_eff_out: &mut DeviceBuffer<f64>,
    ) -> Result<(), BackendError> {
        let n = total.len;
        if vrho.len != n
            || div_c64.len != n
            || vh.len != n
            || v_ion.len != n
            || vxc_out.len != n
            || hxc_out.len != n
            || v_eff_out.len != n
        {
            return Err(BackendError::Shape(format!(
                "finalize_pbe_potentials length mismatch for n={n}"
            )));
        }
        self.raw.finalize_pbe_potentials(
            &vrho.raw,
            &div_c64.raw,
            &vh.raw,
            &v_ion.raw,
            &total.raw,
            threshold,
            screening,
            &mut vxc_out.raw,
            &mut hxc_out.raw,
            &mut v_eff_out.raw,
            n,
        )
    }

    pub fn sum_f64(&mut self, a: &DeviceBuffer<f64>) -> Result<f64, BackendError> {
        self.raw.sum_f64(&a.raw, a.len)
    }

    pub fn dot_f64(
        &mut self,
        a: &DeviceBuffer<f64>,
        b: &DeviceBuffer<f64>,
    ) -> Result<f64, BackendError> {
        if a.len != b.len {
            return Err(BackendError::Shape(format!(
                "dot_f64 len mismatch: {} != {}",
                a.len, b.len
            )));
        }
        self.raw.dot_f64(&a.raw, &b.raw, a.len)
    }

    pub fn weighted_norm_sqr_c64(
        &mut self,
        a: &DeviceBuffer<Complex64>,
        w: &DeviceBuffer<f64>,
    ) -> Result<f64, BackendError> {
        if a.len != w.len {
            return Err(BackendError::Shape(format!(
                "weighted_norm_sqr_c64 len mismatch: {} != {}",
                a.len, w.len
            )));
        }
        self.raw.weighted_norm_sqr_c64(&a.raw, &w.raw, a.len)
    }
}

// ---------------------------------------------------------------------------
// Host-only Delayed-Completion Mock (P1.a contract & driverless CI verification)
// ---------------------------------------------------------------------------

/// Handle returned by [`MockCudaSession::enqueue_op`] representing pending
/// asynchronous stream work that becomes durable only after `synchronize()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MockCompletion {
    pub sequence_id: u64,
    pub epoch: u64,
}

/// Host-only delayed-completion mock session for testing asynchronous stream
/// sequencing, memory-budget admission, stale-epoch detection, delayed error
/// surfacing at synchronization fences, and irreversible session poisoning on
/// driverless hosts. Never used in production numerical runs.
#[derive(Debug)]
pub struct MockCudaSession {
    budget: MemoryBudget,
    counters: BackendCounters,
    current_epoch: u64,
    next_seq: u64,
    completed_seq: u64,
    pending_ops: Vec<(u64, String)>,
    delayed_error: Option<(u64, BackendError)>,
    poisoned: Option<String>,
}

impl MockCudaSession {
    pub fn new(limit_bytes: u64) -> Self {
        Self {
            budget: MemoryBudget::new(limit_bytes, 0, limit_bytes, limit_bytes),
            counters: BackendCounters::default(),
            current_epoch: 0,
            next_seq: 0,
            completed_seq: 0,
            pending_ops: Vec::new(),
            delayed_error: None,
            poisoned: None,
        }
    }

    pub fn budget(&self) -> &MemoryBudget {
        &self.budget
    }

    pub fn counters(&self) -> &BackendCounters {
        &self.counters
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned.is_some()
    }

    pub fn completed_sequence(&self) -> u64 {
        self.completed_seq
    }

    pub fn pending_count(&self) -> usize {
        self.pending_ops.len()
    }

    /// Inject an asynchronous error that will surface when synchronization
    /// reaches or passes `trigger_seq` (modeling a delayed CUDA stream fault).
    pub fn inject_delayed_error(&mut self, trigger_seq: u64, err: BackendError) {
        self.delayed_error = Some((trigger_seq, err));
    }

    pub fn install_epoch(&mut self, epoch: u64) -> Result<(), BackendError> {
        self.ensure_healthy()?;
        if epoch <= self.current_epoch {
            return Err(BackendError::Shape(format!(
                "stale potential epoch {epoch} <= current {}",
                self.current_epoch
            )));
        }
        self.current_epoch = epoch;
        Ok(())
    }

    pub fn admit_alloc(&mut self, bytes: u64, label: &str) -> Result<(), BackendError> {
        self.ensure_healthy()?;
        self.budget.admit(bytes, label)?;
        self.counters.current_device_bytes = self.budget.current_bytes;
        self.counters.peak_device_bytes = self.budget.peak_bytes;
        self.counters.allocation_count = self.budget.allocation_count;
        Ok(())
    }

    pub fn release_alloc(&mut self, bytes: u64) {
        self.budget.release(bytes);
        self.counters.current_device_bytes = self.budget.current_bytes;
        self.counters.free_count = self.budget.free_count;
    }

    /// Enqueue asynchronous work against `expected_epoch`. Does NOT surface
    /// delayed stream errors until [`Self::synchronize`] is called.
    pub fn enqueue_op(
        &mut self,
        label: impl Into<String>,
        expected_epoch: u64,
    ) -> Result<MockCompletion, BackendError> {
        self.ensure_healthy()?;
        if expected_epoch != self.current_epoch {
            return Err(BackendError::ContextMismatch(format!(
                "stale epoch token {expected_epoch}, active epoch is {}",
                self.current_epoch
            )));
        }
        self.next_seq += 1;
        let seq = self.next_seq;
        self.pending_ops.push((seq, label.into()));
        self.counters.kernel_calls += 1;
        Ok(MockCompletion {
            sequence_id: seq,
            epoch: expected_epoch,
        })
    }

    /// Fence all queued async work. Surfaces any injected delayed stream fault
    /// and permanently poisons the session so no silent CPU fallback can occur.
    pub fn synchronize(&mut self) -> Result<(), BackendError> {
        self.ensure_healthy()?;
        self.counters.sync_calls += 1;
        let target_seq = self.next_seq;
        if let Some((trigger_seq, err)) = self.delayed_error.clone()
            && target_seq >= trigger_seq
        {
            self.pending_ops.clear();
            self.poisoned = Some(err.to_string());
            return Err(err);
        }
        self.completed_seq = target_seq;
        self.pending_ops.clear();
        Ok(())
    }

    fn ensure_healthy(&self) -> Result<(), BackendError> {
        if let Some(reason) = &self.poisoned {
            return Err(BackendError::Poisoned(reason.clone()));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mock_delayed_completion_and_poisoning_latch() {
        let mut mock = MockCudaSession::new(4096);
        mock.install_epoch(1).unwrap();
        mock.admit_alloc(2048, "wave_panel").unwrap();
        assert_eq!(mock.budget().remaining(), 2048);

        // Exceeding budget fails cleanly before compute without poisoning.
        let oom = mock.admit_alloc(4096, "oversized_box").unwrap_err();
        assert!(matches!(oom, BackendError::OutOfMemory { .. }));
        assert!(!mock.is_poisoned());

        // Stale epoch is rejected before enqueue.
        assert!(matches!(
            mock.enqueue_op("stale_apply", 0),
            Err(BackendError::ContextMismatch(_))
        ));

        // Enqueue 2 async ops; inject a delayed stream fault on op 2.
        mock.inject_delayed_error(2, BackendError::DeviceLost("simulated ECC fault".into()));
        let c1 = mock.enqueue_op("scatter_fft", 1).unwrap();
        let c2 = mock.enqueue_op("zgemm_gram", 1).unwrap();
        assert_eq!(c1.sequence_id, 1);
        assert_eq!(c2.sequence_id, 2);
        assert_eq!(mock.pending_count(), 2);
        assert_eq!(mock.completed_sequence(), 0);

        // Fault surfaces on synchronize and permanently poisons the session.
        let err = mock.synchronize().unwrap_err();
        assert!(matches!(err, BackendError::DeviceLost(_)));
        assert!(mock.is_poisoned());

        // Subsequent operations fail immediately with Poisoned (no silent recovery).
        assert!(matches!(
            mock.enqueue_op("after_poison", 1),
            Err(BackendError::Poisoned(_))
        ));
        assert!(matches!(mock.synchronize(), Err(BackendError::Poisoned(_))));
    }

    #[test]
    fn memory_budget_estimate_matches_design_formula_and_catches_overflow() {
        let spec = ComplexSolveMemorySpec {
            g_rows: 1000,
            bands: 16,
            max_subspace: 32,
            projectors: 24,
            tile_cols: 8,
            grid_points: 13824,
            q_projected_mats: 4,
            n_real_fields: 10,
            n_diag_vecs: 2,
            coupling_elements: 64,
            retained_g_elements: 16000,
            retained_plane_samples: 0,
            other_complex_grids: 41472,
            index_bytes: 65536,
            fft_workspace_bytes: 1_048_576,
            blas_workspace_bytes: 2_097_152,
            context_reserve_bytes: 536_870_912,
            staging_bytes: 1_048_576,
        };
        let bytes = spec.estimate_bytes().unwrap();
        assert!(bytes > 540_000_000);

        let huge = ComplexSolveMemorySpec {
            g_rows: usize::MAX,
            bands: usize::MAX,
            ..Default::default()
        };
        assert!(matches!(huge.estimate_bytes(), Err(BackendError::Shape(_))));
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn cpu_only_build_rejects_cuda_session_cleanly() {
        const { assert!(!CUDA_COMPILED) };
        let err = Session::new(0, None)
            .err()
            .expect("must fail without cuda feature");
        assert!(matches!(err, BackendError::Unsupported(_)));
    }
}
