//! Safe RAII CUDA session, primary-context lease, device buffer, cuBLAS/cuFFT
//! ownership, and AOT FP64 kernel dispatch.
//!
//! Teardown invariant:
//! 1. Synchronize the session's ordered stream (even on panic unwind).
//! 2. Destroy all cached cuFFT plans (`cufftDestroy`).
//! 3. Destroy the stream-bound cuBLAS handle (`cublasDestroy_v2`).
//! 4. Unload the AOT `.cubin` module (`cuModuleUnload`).
//! 5. Free internal scratch buffers (`cuMemFree_v2`).
//! 6. Destroy timing events (`cuEventDestroy_v2`).
//! 7. Once the last `DeviceBuf` referencing `ContextLease` drops, synchronize
//!    and destroy the stream (`cuStreamDestroy_v2`) and release the primary
//!    context (`cuDevicePrimaryCtxRelease_v2` — NEVER `cuDeviceReset`).

use crate::error::{BackendCounters, CudaError, DeviceProvenance, MemoryBudget};
use crate::ffi::{
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    CU_EVENT_DEFAULT, CU_STREAM_NON_BLOCKING, CUBLAS_OP_C, CUBLAS_OP_N, CUBLAS_OP_T,
    CUBLAS_PEDANTIC_MATH, CUDA_ERROR_NOT_READY, CUDA_SUCCESS, CUFFT_FORWARD, CUFFT_INVERSE,
    CUFFT_Z2Z, CuContext, CuDevice, CuDevicePtr, CuDoubleComplex, CuEvent, CuFunction, CuModule,
    CuStream, CublasHandleRaw, CudaApis, CufftHandleRaw,
};
use num_complex::Complex64;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

// Include build.rs generated AOT kernel `.cubin` bytes & SHA-256 manifest.
#[allow(dead_code)]
mod manifest {
    include!(concat!(env!("OUT_DIR"), "/p1_kernels_manifest.rs"));
}

static NEXT_SESSION_ID: AtomicU64 = AtomicU64::new(1);

const REDUCE_BLOCK: u32 = 256;
const MAX_REDUCE_BLOCKS: u32 = 256;
const DEFAULT_RESERVE_BYTES: u64 = 512 * 1024 * 1024; // 512 MiB driver/runtime reserve

/// Shared primary-context + stream + budget lease held by `CudaSession` and
/// every `RawDeviceBuf` allocated from it. Guarantees that `cuMemFree_v2`
/// always runs before stream destruction and primary-context release even
/// under arbitrary drop order or panic unwind.
pub(crate) struct ContextLease {
    pub apis: &'static CudaApis,
    pub session_id: u64,
    pub device: CuDevice,
    pub ctx: CuContext,
    pub stream: CuStream,
    pub budget: Mutex<MemoryBudget>,
}

// SAFETY: Access to `ContextLease` is either immutable (`apis`, `session_id`,
// `device`, `ctx`, `stream`) or mutex-protected (`budget`), and every driver
// call activates `ctx` on the calling thread via `cuCtxSetCurrent`.
unsafe impl Send for ContextLease {}
// SAFETY: See `Send` invariant above.
unsafe impl Sync for ContextLease {}

impl ContextLease {
    pub(crate) fn activate(&self) -> Result<(), CudaError> {
        // SAFETY: `self.ctx` is a live primary context retained by this lease.
        let code = unsafe { (self.apis.cu_ctx_set_current)(self.ctx) };
        self.apis.check_cu(code, "cuCtxSetCurrent")
    }
}

impl Drop for ContextLease {
    fn drop(&mut self) {
        // SAFETY: All device allocations, plans, handles, and modules using
        // this lease have already been dropped. Synchronize, destroy stream,
        // and release the primary context (NEVER cuDeviceReset).
        unsafe {
            let _ = (self.apis.cu_ctx_set_current)(self.ctx);
            if !self.stream.is_null() {
                let _ = (self.apis.cu_stream_synchronize)(self.stream);
                let _ = (self.apis.cu_stream_destroy)(self.stream);
            }
            let _ = (self.apis.cu_device_primary_ctx_release)(self.device);
        }
    }
}

/// RAII device memory buffer tracked against `MemoryBudget` and tagged with `session_id`.
pub struct RawDeviceBuf {
    lease: Arc<ContextLease>,
    ptr: CuDevicePtr,
    byte_len: usize,
}

// SAFETY: Device pointer is an opaque GPU address owned exclusively by this
// buffer; drop activates the owning context before freeing.
unsafe impl Send for RawDeviceBuf {}

impl RawDeviceBuf {
    pub fn session_id(&self) -> u64 {
        self.lease.session_id
    }

    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    pub(crate) fn ptr(&self) -> CuDevicePtr {
        self.ptr
    }

    pub(crate) fn ptr_offset_bytes(&self, byte_offset: usize) -> Result<CuDevicePtr, CudaError> {
        if byte_offset > self.byte_len {
            return Err(CudaError::Shape(format!(
                "device buffer byte offset {byte_offset} exceeds length {}",
                self.byte_len
            )));
        }
        if self.byte_len == 0 {
            return Ok(0);
        }
        self.ptr
            .checked_add(byte_offset as u64)
            .ok_or_else(|| CudaError::Shape("device pointer arithmetic overflow".into()))
    }
}

impl Drop for RawDeviceBuf {
    fn drop(&mut self) {
        if self.ptr != 0 {
            // SAFETY: `self.lease` keeps the primary context and stream alive.
            // Fence the stream before freeing so no asynchronous operation can
            // read/write freed memory, then release the allocation and budget.
            unsafe {
                let _ = (self.lease.apis.cu_ctx_set_current)(self.lease.ctx);
                let _ = (self.lease.apis.cu_stream_synchronize)(self.lease.stream);
                let _ = (self.lease.apis.cu_mem_free)(self.ptr);
            }
            self.ptr = 0;
        }
        if self.byte_len > 0
            && let Ok(mut b) = self.lease.budget.lock()
        {
            b.release(self.byte_len as u64);
        }
    }
}

/// Matrix transpose/adjoint selector matching `dft_numerics::linalg::MatrixOp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlasOp {
    Identity,
    Transpose,
    Adjoint,
}

impl BlasOp {
    fn to_cublas(self) -> c_int {
        match self {
            Self::Identity => CUBLAS_OP_N,
            Self::Transpose => CUBLAS_OP_T,
            Self::Adjoint => CUBLAS_OP_C,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct FftPlanKey {
    dims: [usize; 3],
    batch: usize,
}

struct CachedFftPlan {
    handle: CufftHandleRaw,
    work_size: u64,
}

struct KernelTable {
    k_permute_f64_scatter: CuFunction,
    k_permute_f64_gather: CuFunction,
    k_scatter_pw_to_fft_batch: CuFunction,
    k_mul_real_potential_batch: CuFunction,
    k_gather_fft_scale_add_kinetic_batch: CuFunction,
    k_gather_fft_scale_axpy_batch: CuFunction,
    k_apply_block_diagonal_coupling: CuFunction,
    k_accumulate_density_tile: CuFunction,
    k_copy_columns_c64: CuFunction,
    k_gather_columns_c64: CuFunction,
    k_compact_scale_columns_c64: CuFunction,
    k_davidson_precondition: CuFunction,
    k_col_axpy_c64: CuFunction,
    k_col_norm_sqr_stage1: CuFunction,
    k_residual_norm_sqr_stage1: CuFunction,
    k_weighted_diag_expectation_stage1: CuFunction,
    k_col_real_inner_product_stage1: CuFunction,
    k_reduce_cols_finalize_f64: CuFunction,
    k_col_dot_c64_stage1: CuFunction,
    k_reduce_finalize_c64: CuFunction,
    k_sum_f64_stage1: CuFunction,
    k_dot_f64_stage1: CuFunction,
    k_weighted_norm_sqr_c64_stage1: CuFunction,
    k_check_finite_c64: CuFunction,
    k_check_finite_f64: CuFunction,
    k_real_to_complex: CuFunction,
    k_scale_c64: CuFunction,
    k_apply_coulomb_g: CuFunction,
    k_complex_to_real_f64_stage1: CuFunction,
    k_reduce_max_finalize_f64: CuFunction,
    k_add_f64: CuFunction,
    k_sub_f64: CuFunction,
    k_add_c64: CuFunction,
    k_screen_density_r_stage1: CuFunction,
    k_reduce_sum_u64_finalize: CuFunction,
    k_apply_grad_multipliers_batch3: CuFunction,
    k_form_rho_sigma: CuFunction,
    k_form_fluxes_batch3: CuFunction,
    k_accumulate_divergence_g: CuFunction,
    k_finalize_pbe_potentials: CuFunction,
}

/// Reusable monotonically-grown internal scratch buffers for reduction partials
/// and small host-argument staging, avoiding allocator churn inside inner loops.
struct InternalScratch {
    partials_f64: Option<RawDeviceBuf>,
    out_f64: Option<RawDeviceBuf>,
    partials_c64: Option<RawDeviceBuf>,
    out_c64: Option<RawDeviceBuf>,
    partials_u64: Option<RawDeviceBuf>,
    out_u64: Option<RawDeviceBuf>,
    flag_u32: Option<RawDeviceBuf>,
    stage_f64: Option<RawDeviceBuf>,
    stage_u32: Option<RawDeviceBuf>,
}

impl InternalScratch {
    fn empty() -> Self {
        Self {
            partials_f64: None,
            out_f64: None,
            partials_c64: None,
            out_c64: None,
            partials_u64: None,
            out_u64: None,
            flag_u32: None,
            stage_f64: None,
            stage_u32: None,
        }
    }
}

/// Single rank-local CUDA execution session owning one stream, one cuBLAS
/// handle (`CUBLAS_PEDANTIC_MATH`), cached 3D Z2Z cuFFT plans, AOT FP64
/// kernels, memory budget, counters, and poisoned-session latch.
pub struct RawSession {
    lease: Arc<ContextLease>,
    provenance: DeviceProvenance,
    cublas: CublasHandleRaw,
    fft_plans: HashMap<FftPlanKey, CachedFftPlan>,
    module: CuModule,
    kernels: KernelTable,
    evt_start: CuEvent,
    evt_end: CuEvent,
    timing_armed: bool,
    scratch: InternalScratch,
    counters: BackendCounters,
    poisoned: Option<String>,
}

// SAFETY: `RawSession` is owned by a single caller (`&mut self` for all
// mutations); every CUDA call activates the retained primary context first.
unsafe impl Send for RawSession {}

fn format_uuid(bytes: &[u8; 16]) -> String {
    format!(
        "GPU-{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[0],
        bytes[1],
        bytes[2],
        bytes[3],
        bytes[4],
        bytes[5],
        bytes[6],
        bytes[7],
        bytes[8],
        bytes[9],
        bytes[10],
        bytes[11],
        bytes[12],
        bytes[13],
        bytes[14],
        bytes[15]
    )
}

fn load_fn(apis: &CudaApis, module: CuModule, name: &str) -> Result<CuFunction, CudaError> {
    let cname = CString::new(name).map_err(|e| CudaError::LibraryFailure {
        library: "p1_kernels.cubin".into(),
        detail: format!("invalid kernel symbol `{name}`: {e}"),
    })?;
    let mut func: CuFunction = std::ptr::null_mut();
    // SAFETY: `module` is a live loaded CUmodule and `cname` is NUL-terminated.
    let code = unsafe { (apis.cu_module_get_function)(&mut func, module, cname.as_ptr()) };
    apis.check_cu(code, &format!("cuModuleGetFunction({name})"))?;
    Ok(func)
}

fn blocks_1d(n: u64, threads: u32) -> Result<u32, CudaError> {
    if n == 0 {
        return Ok(0);
    }
    let blocks = n.div_ceil(u64::from(threads));
    u32::try_from(blocks)
        .map_err(|_| CudaError::Shape(format!("1D grid size {blocks} exceeds u32::MAX")))
}

fn reduce_blocks(n: u64) -> u32 {
    if n == 0 {
        return 1;
    }
    let needed = n.div_ceil(u64::from(REDUCE_BLOCK));
    needed.min(u64::from(MAX_REDUCE_BLOCKS)) as u32
}

fn checked_c_int(v: usize, label: &str) -> Result<c_int, CudaError> {
    c_int::try_from(v).map_err(|_| CudaError::Shape(format!("{label} ({v}) exceeds C int limit")))
}

impl RawSession {
    /// Lazily load CUDA/cuBLAS/cuFFT libraries, probe `visible_device`,
    /// retain its primary context, create stream + handles, and load the AOT
    /// FP64 `.cubin` module.
    pub fn new(visible_device: u32, memory_budget_bytes: Option<u64>) -> Result<Self, CudaError> {
        let t0 = Instant::now();
        let apis = CudaApis::load()?;

        // SAFETY: `cuInit(0)` initializes the CUDA driver API; safe to call multiple times.
        let code = unsafe { (apis.cu_init)(0) };
        apis.check_cu(code, "cuInit")?;

        let mut driver_version: c_int = 0;
        // SAFETY: Valid pointer to `c_int`.
        let code = unsafe { (apis.cu_driver_get_version)(&mut driver_version) };
        apis.check_cu(code, "cuDriverGetVersion")?;

        let mut count: c_int = 0;
        // SAFETY: Valid pointer to `c_int`.
        let code = unsafe { (apis.cu_device_get_count)(&mut count) };
        apis.check_cu(code, "cuDeviceGetCount")?;
        if count <= 0 {
            return Err(CudaError::Unsupported(
                "no visible CUDA devices found (CUDA_VISIBLE_DEVICES may be empty)".into(),
            ));
        }
        let dev_idx = c_int::try_from(visible_device).map_err(|_| {
            CudaError::Unsupported(format!("gpu_device ordinal {visible_device} out of range"))
        })?;
        if dev_idx >= count {
            return Err(CudaError::Unsupported(format!(
                "requested gpu_device {visible_device}, but only {count} visible CUDA device(s) exist"
            )));
        }

        let mut device: CuDevice = 0;
        // SAFETY: `dev_idx` is in `0..count`.
        let code = unsafe { (apis.cu_device_get)(&mut device, dev_idx) };
        apis.check_cu(code, "cuDeviceGet")?;

        let mut name_buf = [0 as c_char; 256];
        // SAFETY: `name_buf` is a 256-byte writable buffer and `device` is valid.
        let code = unsafe { (apis.cu_device_get_name)(name_buf.as_mut_ptr(), 256, device) };
        apis.check_cu(code, "cuDeviceGetName")?;
        // SAFETY: Driver NUL-terminates `name_buf` within 256 bytes.
        let device_name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        let mut uuid_bytes = [0u8; 16];
        // SAFETY: Valid 16-byte buffer and valid device handle.
        let code = unsafe { (apis.cu_device_get_uuid)(&mut uuid_bytes, device) };
        apis.check_cu(code, "cuDeviceGetUuid")?;
        let device_uuid = format_uuid(&uuid_bytes);

        let mut cc_major: c_int = 0;
        let mut cc_minor: c_int = 0;
        // SAFETY: Valid pointers and device handle.
        let code = unsafe {
            (apis.cu_device_get_attribute)(
                &mut cc_major,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                device,
            )
        };
        apis.check_cu(code, "cuDeviceGetAttribute(COMPUTE_CAPABILITY_MAJOR)")?;
        // SAFETY: Valid pointers and device handle.
        let code = unsafe {
            (apis.cu_device_get_attribute)(
                &mut cc_minor,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                device,
            )
        };
        apis.check_cu(code, "cuDeviceGetAttribute(COMPUTE_CAPABILITY_MINOR)")?;

        // Verify device compute capability is compatible with compiled cubin arch.
        let compiled_sm = manifest::KERNEL_ARCH
            .strip_prefix("sm_")
            .and_then(|s| s.parse::<i32>().ok());
        let device_sm = cc_major * 10 + cc_minor;
        if let Some(req_sm) = compiled_sm
            && device_sm < req_sm
        {
            return Err(CudaError::Unsupported(format!(
                "device {device_name} has sm_{device_sm}, but AOT kernels were compiled for {}",
                manifest::KERNEL_ARCH
            )));
        }

        let mut total_mem: usize = 0;
        // SAFETY: Valid pointer and device handle.
        let code = unsafe { (apis.cu_device_total_mem)(&mut total_mem, device) };
        apis.check_cu(code, "cuDeviceTotalMem_v2")?;

        let mut ctx: CuContext = std::ptr::null_mut();
        // SAFETY: Retain primary context (paired with cuDevicePrimaryCtxRelease_v2 on drop).
        let code = unsafe { (apis.cu_device_primary_ctx_retain)(&mut ctx, device) };
        apis.check_cu(code, "cuDevicePrimaryCtxRetain")?;

        // Immediately wrap primary context in ContextLease so any subsequent
        // init error cleanly releases the primary context without leaking.
        // SAFETY: `ctx` was just retained above.
        let code = unsafe { (apis.cu_ctx_set_current)(ctx) };
        if let Err(e) = apis.check_cu(code, "cuCtxSetCurrent") {
            // SAFETY: Release retained context before returning error.
            unsafe {
                let _ = (apis.cu_device_primary_ctx_release)(device);
            }
            return Err(e);
        }

        let mut free_mem: usize = 0;
        let mut ctx_total_mem: usize = 0;
        // SAFETY: Primary context is active on this thread.
        let code = unsafe { (apis.cu_mem_get_info)(&mut free_mem, &mut ctx_total_mem) };
        if let Err(e) = apis.check_cu(code, "cuMemGetInfo_v2") {
            // SAFETY: Release retained context before returning error.
            unsafe {
                let _ = (apis.cu_device_primary_ctx_release)(device);
            }
            return Err(e);
        }

        let mut stream: CuStream = std::ptr::null_mut();
        // SAFETY: Primary context is active on this thread.
        let code = unsafe { (apis.cu_stream_create)(&mut stream, CU_STREAM_NON_BLOCKING) };
        if let Err(e) = apis.check_cu(code, "cuStreamCreate") {
            // SAFETY: Release retained context before returning error.
            unsafe {
                let _ = (apis.cu_device_primary_ctx_release)(device);
            }
            return Err(e);
        }

        let default_cap = (free_mem as u64).saturating_sub(DEFAULT_RESERVE_BYTES);
        let limit_bytes = memory_budget_bytes.unwrap_or(default_cap);
        let session_id = NEXT_SESSION_ID.fetch_add(1, Ordering::Relaxed);
        let lease = Arc::new(ContextLease {
            apis,
            session_id,
            device,
            ctx,
            stream,
            budget: Mutex::new(MemoryBudget::new(
                limit_bytes,
                DEFAULT_RESERVE_BYTES,
                free_mem as u64,
                total_mem as u64,
            )),
        });

        // Create stream-bound cuBLAS handle in strict CUBLAS_PEDANTIC_MATH mode.
        let mut cublas: CublasHandleRaw = std::ptr::null_mut();
        // SAFETY: Primary context is current on this thread.
        let code = unsafe { (apis.cublas_create)(&mut cublas) };
        apis.check_cublas(code, "cublasCreate_v2")?;

        let init_cublas = (|| -> Result<i32, CudaError> {
            // SAFETY: `cublas` and `lease.stream` are valid in the active context.
            let c1 = unsafe { (apis.cublas_set_stream)(cublas, lease.stream) };
            apis.check_cublas(c1, "cublasSetStream_v2")?;
            // SAFETY: `cublas` is valid; CUBLAS_PEDANTIC_MATH enforces strict FP64.
            let c2 = unsafe { (apis.cublas_set_math_mode)(cublas, CUBLAS_PEDANTIC_MATH) };
            apis.check_cublas(c2, "cublasSetMathMode(CUBLAS_PEDANTIC_MATH)")?;
            let mut v: c_int = 0;
            // SAFETY: Valid handle and pointer.
            let c3 = unsafe { (apis.cublas_get_version)(cublas, &mut v) };
            apis.check_cublas(c3, "cublasGetVersion_v2")?;
            Ok(v)
        })();
        let cublas_version = match init_cublas {
            Ok(v) => v,
            Err(e) => {
                // SAFETY: Destroy partially initialized handle before error return.
                unsafe {
                    let _ = (apis.cublas_destroy)(cublas);
                }
                return Err(e);
            }
        };

        let mut cufft_version: c_int = 0;
        // SAFETY: Valid pointer to `c_int`.
        let code = unsafe { (apis.cufft_get_version)(&mut cufft_version) };
        if let Err(e) = apis.check_cufft(code, "cufftGetVersion") {
            // SAFETY: Destroy cuBLAS handle before error return.
            unsafe {
                let _ = (apis.cublas_destroy)(cublas);
            }
            return Err(e);
        }

        // Load ahead-of-time compiled `.cubin` module.
        let mut module: CuModule = std::ptr::null_mut();
        // SAFETY: `P1_KERNELS_CUBIN` is a valid ELF cubin byte slice compiled by build.rs.
        let code = unsafe {
            (apis.cu_module_load_data)(
                &mut module,
                manifest::P1_KERNELS_CUBIN.as_ptr().cast::<c_void>(),
            )
        };
        if let Err(e) = apis.check_cu(code, "cuModuleLoadData(p1_kernels.cubin)") {
            // SAFETY: Destroy cuBLAS handle before error return.
            unsafe {
                let _ = (apis.cublas_destroy)(cublas);
            }
            return Err(e);
        }

        let load_kernels = || -> Result<KernelTable, CudaError> {
            Ok(KernelTable {
                k_permute_f64_scatter: load_fn(apis, module, "k_permute_f64_scatter")?,
                k_permute_f64_gather: load_fn(apis, module, "k_permute_f64_gather")?,
                k_scatter_pw_to_fft_batch: load_fn(apis, module, "k_scatter_pw_to_fft_batch")?,
                k_mul_real_potential_batch: load_fn(apis, module, "k_mul_real_potential_batch")?,
                k_gather_fft_scale_add_kinetic_batch: load_fn(
                    apis,
                    module,
                    "k_gather_fft_scale_add_kinetic_batch",
                )?,
                k_gather_fft_scale_axpy_batch: load_fn(
                    apis,
                    module,
                    "k_gather_fft_scale_axpy_batch",
                )?,
                k_apply_block_diagonal_coupling: load_fn(
                    apis,
                    module,
                    "k_apply_block_diagonal_coupling",
                )?,
                k_accumulate_density_tile: load_fn(apis, module, "k_accumulate_density_tile")?,
                k_copy_columns_c64: load_fn(apis, module, "k_copy_columns_c64")?,
                k_gather_columns_c64: load_fn(apis, module, "k_gather_columns_c64")?,
                k_compact_scale_columns_c64: load_fn(apis, module, "k_compact_scale_columns_c64")?,
                k_davidson_precondition: load_fn(apis, module, "k_davidson_precondition")?,
                k_col_axpy_c64: load_fn(apis, module, "k_col_axpy_c64")?,
                k_col_norm_sqr_stage1: load_fn(apis, module, "k_col_norm_sqr_stage1")?,
                k_residual_norm_sqr_stage1: load_fn(apis, module, "k_residual_norm_sqr_stage1")?,
                k_weighted_diag_expectation_stage1: load_fn(
                    apis,
                    module,
                    "k_weighted_diag_expectation_stage1",
                )?,
                k_col_real_inner_product_stage1: load_fn(
                    apis,
                    module,
                    "k_col_real_inner_product_stage1",
                )?,
                k_reduce_cols_finalize_f64: load_fn(apis, module, "k_reduce_cols_finalize_f64")?,
                k_col_dot_c64_stage1: load_fn(apis, module, "k_col_dot_c64_stage1")?,
                k_reduce_finalize_c64: load_fn(apis, module, "k_reduce_finalize_c64")?,
                k_sum_f64_stage1: load_fn(apis, module, "k_sum_f64_stage1")?,
                k_dot_f64_stage1: load_fn(apis, module, "k_dot_f64_stage1")?,
                k_weighted_norm_sqr_c64_stage1: load_fn(
                    apis,
                    module,
                    "k_weighted_norm_sqr_c64_stage1",
                )?,
                k_check_finite_c64: load_fn(apis, module, "k_check_finite_c64")?,
                k_check_finite_f64: load_fn(apis, module, "k_check_finite_f64")?,
                k_real_to_complex: load_fn(apis, module, "k_real_to_complex")?,
                k_scale_c64: load_fn(apis, module, "k_scale_c64")?,
                k_apply_coulomb_g: load_fn(apis, module, "k_apply_coulomb_g")?,
                k_complex_to_real_f64_stage1: load_fn(
                    apis,
                    module,
                    "k_complex_to_real_f64_stage1",
                )?,
                k_reduce_max_finalize_f64: load_fn(apis, module, "k_reduce_max_finalize_f64")?,
                k_add_f64: load_fn(apis, module, "k_add_f64")?,
                k_sub_f64: load_fn(apis, module, "k_sub_f64")?,
                k_add_c64: load_fn(apis, module, "k_add_c64")?,
                k_screen_density_r_stage1: load_fn(apis, module, "k_screen_density_r_stage1")?,
                k_reduce_sum_u64_finalize: load_fn(apis, module, "k_reduce_sum_u64_finalize")?,
                k_apply_grad_multipliers_batch3: load_fn(
                    apis,
                    module,
                    "k_apply_grad_multipliers_batch3",
                )?,
                k_form_rho_sigma: load_fn(apis, module, "k_form_rho_sigma")?,
                k_form_fluxes_batch3: load_fn(apis, module, "k_form_fluxes_batch3")?,
                k_accumulate_divergence_g: load_fn(apis, module, "k_accumulate_divergence_g")?,
                k_finalize_pbe_potentials: load_fn(apis, module, "k_finalize_pbe_potentials")?,
            })
        };
        let kernels = match load_kernels() {
            Ok(k) => k,
            Err(e) => {
                // SAFETY: Unload module and destroy cuBLAS handle before returning error.
                unsafe {
                    let _ = (apis.cu_module_unload)(module);
                    let _ = (apis.cublas_destroy)(cublas);
                }
                return Err(e);
            }
        };

        let mut evt_start: CuEvent = std::ptr::null_mut();
        let mut evt_end: CuEvent = std::ptr::null_mut();
        // SAFETY: Context is active; create two default timing events.
        let c_ev1 = unsafe { (apis.cu_event_create)(&mut evt_start, CU_EVENT_DEFAULT) };
        let ev_res = apis.check_cu(c_ev1, "cuEventCreate(start)").and_then(|()| {
            // SAFETY: Context is active; create second default timing event.
            let c_ev2 = unsafe { (apis.cu_event_create)(&mut evt_end, CU_EVENT_DEFAULT) };
            apis.check_cu(c_ev2, "cuEventCreate(end)")
        });
        if let Err(e) = ev_res {
            // SAFETY: Clean up created resources before error return.
            unsafe {
                if !evt_start.is_null() {
                    let _ = (apis.cu_event_destroy)(evt_start);
                }
                if !evt_end.is_null() {
                    let _ = (apis.cu_event_destroy)(evt_end);
                }
                let _ = (apis.cu_module_unload)(module);
                let _ = (apis.cublas_destroy)(cublas);
            }
            return Err(e);
        }

        let cold_init_ms = t0.elapsed().as_secs_f64() * 1e3;
        let driver_version_str =
            format!("{}.{}", driver_version / 1000, (driver_version % 1000) / 10);
        let toolkit_version_str = format!(
            "cuda-driver={driver_version_str},cublas={cublas_version},cufft={cufft_version}"
        );
        let provenance = DeviceProvenance {
            device_name,
            device_uuid,
            gpu_device: visible_device,
            device_count: count as u32,
            compute_capability: (cc_major, cc_minor),
            driver_version: driver_version_str,
            toolkit_version: toolkit_version_str,
            driver_version_raw: driver_version,
            cublas_version,
            cufft_version,
            kernel_arch: manifest::KERNEL_ARCH.to_string(),
            kernel_compiler_flags: manifest::KERNEL_COMPILER_FLAGS.to_string(),
            kernel_source_sha256: manifest::KERNEL_SOURCE_SHA256.to_string(),
            kernel_cubin_sha256: manifest::KERNEL_CUBIN_SHA256.to_string(),
            kernel_manifest_sha256: manifest::KERNEL_MANIFEST_SHA256.to_string(),
            loaded_libraries: apis.loaded_libraries.clone(),
            device_total_bytes: total_mem as u64,
            device_free_at_admission_bytes: free_mem as u64,
            memory_budget_bytes: limit_bytes,
        };
        let counters = BackendCounters {
            cold_init_ms,
            ..BackendCounters::default()
        };

        Ok(Self {
            lease,
            provenance,
            cublas,
            fft_plans: HashMap::new(),
            module,
            kernels,
            evt_start,
            evt_end,
            timing_armed: false,
            scratch: InternalScratch::empty(),
            counters,
            poisoned: None,
        })
    }

    pub fn session_id(&self) -> u64 {
        self.lease.session_id
    }

    pub fn provenance(&self) -> &DeviceProvenance {
        &self.provenance
    }

    pub fn budget(&self) -> MemoryBudget {
        self.lease.budget.lock().expect("budget lock").clone()
    }

    pub fn counters(&self) -> BackendCounters {
        let mut c = self.counters.clone();
        let b = self.lease.budget.lock().expect("budget lock");
        c.peak_device_bytes = b.peak_bytes;
        c.current_device_bytes = b.current_bytes;
        c.allocation_count = b.allocation_count;
        c.free_count = b.free_count;
        c.fft_workspace_bytes = b.fft_workspace_bytes;
        c
    }

    pub fn record_h_apply(&mut self) {
        self.counters.h_apply_calls += 1;
    }

    pub fn record_density_call(&mut self) {
        self.counters.density_calls += 1;
    }

    pub fn record_pbe_spectral_call(&mut self) {
        self.counters.pbe_spectral_calls += 1;
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned.is_some()
    }

    /// Explicitly poison this session (e.g. for delayed-error/fault tests or
    /// fatal numerical violation). Once poisoned, all further operations fail
    /// with `CudaError::Poisoned` and never fall back to CPU.
    pub fn poison(&mut self, reason: impl Into<String>) {
        if self.poisoned.is_none() {
            self.poisoned = Some(reason.into());
        }
    }

    fn ensure_healthy(&self) -> Result<(), CudaError> {
        if let Some(reason) = &self.poisoned {
            return Err(CudaError::Poisoned(reason.clone()));
        }
        self.lease.activate()
    }

    fn check_buf(&self, buf: &RawDeviceBuf, label: &str) -> Result<(), CudaError> {
        if buf.session_id() != self.lease.session_id {
            return Err(CudaError::ContextMismatch(format!(
                "{label} belongs to session {}, expected {}",
                buf.session_id(),
                self.lease.session_id
            )));
        }
        Ok(())
    }

    fn fail_and_poison<T>(&mut self, err: CudaError) -> Result<T, CudaError> {
        match &err {
            CudaError::LibraryFailure { .. }
            | CudaError::DeviceLost(_)
            | CudaError::NonFinite(_) => {
                self.poison(err.to_string());
            }
            _ => {}
        }
        Err(err)
    }

    fn arm_timing(&mut self) -> Result<(), CudaError> {
        if !self.timing_armed {
            // SAFETY: Context active, `evt_start` and `stream` are valid.
            let code =
                unsafe { (self.lease.apis.cu_event_record)(self.evt_start, self.lease.stream) };
            if let Err(e) = self.lease.apis.check_cu(code, "cuEventRecord(start)") {
                return self.fail_and_poison(e);
            }
            self.timing_armed = true;
        }
        Ok(())
    }

    /// Synchronize the ordered session stream, accumulate GPU elapsed time via
    /// CUDA events, and latch any asynchronous stream error into poisoned state.
    pub fn synchronize(&mut self) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.counters.sync_calls += 1;
        if self.timing_armed {
            // SAFETY: Context active, `evt_end` and `stream` are valid.
            let c1 = unsafe { (self.lease.apis.cu_event_record)(self.evt_end, self.lease.stream) };
            if let Err(e) = self.lease.apis.check_cu(c1, "cuEventRecord(end)") {
                return self.fail_and_poison(e);
            }
            // SAFETY: Synchronizing `evt_end` completes all prior stream ops.
            let c2 = unsafe { (self.lease.apis.cu_event_synchronize)(self.evt_end) };
            if let Err(e) = self.lease.apis.check_cu(c2, "cuEventSynchronize(end)") {
                return self.fail_and_poison(e);
            }
            let mut ms: f32 = 0.0;
            // SAFETY: Both events have completed on the stream.
            let c3 = unsafe {
                (self.lease.apis.cu_event_elapsed_time)(&mut ms, self.evt_start, self.evt_end)
            };
            self.timing_armed = false;
            if let Err(e) = self.lease.apis.check_cu(c3, "cuEventElapsedTime") {
                return self.fail_and_poison(e);
            }
            if ms.is_finite() && ms >= 0.0 {
                self.counters.gpu_elapsed_ms += f64::from(ms);
            }
            Ok(())
        } else {
            // SAFETY: Context active and `stream` is valid.
            let code = unsafe { (self.lease.apis.cu_stream_synchronize)(self.lease.stream) };
            if let Err(e) = self.lease.apis.check_cu(code, "cuStreamSynchronize") {
                return self.fail_and_poison(e);
            }
            Ok(())
        }
    }

    /// Non-blocking stream health query; poisons session on sticky error.
    pub fn poll_health(&mut self) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        // SAFETY: Context active and `stream` is valid.
        let code = unsafe { (self.lease.apis.cu_stream_query)(self.lease.stream) };
        if code == CUDA_SUCCESS || code == CUDA_ERROR_NOT_READY {
            return Ok(());
        }
        let err = self.lease.apis.check_cu(code, "cuStreamQuery").unwrap_err();
        self.fail_and_poison(err)
    }

    /// Allocate `byte_len` bytes on device after checking `MemoryBudget`.
    pub fn alloc_bytes(&mut self, byte_len: usize, label: &str) -> Result<RawDeviceBuf, CudaError> {
        self.ensure_healthy()?;
        if byte_len == 0 {
            return Ok(RawDeviceBuf {
                lease: Arc::clone(&self.lease),
                ptr: 0,
                byte_len: 0,
            });
        }
        {
            let mut b = self.lease.budget.lock().expect("budget lock");
            b.admit(byte_len as u64, label)?;
        }
        let mut ptr: CuDevicePtr = 0;
        // SAFETY: Context is active and `byte_len > 0`.
        let code = unsafe { (self.lease.apis.cu_mem_alloc)(&mut ptr, byte_len) };
        if let Err(e) = self.lease.apis.check_cu(code, "cuMemAlloc_v2") {
            let mut b = self.lease.budget.lock().expect("budget lock");
            b.release(byte_len as u64);
            return Err(e);
        }
        Ok(RawDeviceBuf {
            lease: Arc::clone(&self.lease),
            ptr,
            byte_len,
        })
    }

    pub fn zero_bytes(
        &mut self,
        dst: &mut RawDeviceBuf,
        byte_offset: usize,
        byte_len: usize,
    ) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.check_buf(dst, "zero_bytes.dst")?;
        if byte_len == 0 {
            return Ok(());
        }
        let end = byte_offset
            .checked_add(byte_len)
            .ok_or_else(|| CudaError::Shape("zero_bytes offset overflow".into()))?;
        if end > dst.byte_len {
            return Err(CudaError::Shape(format!(
                "zero_bytes range {byte_offset}..{end} exceeds buffer length {}",
                dst.byte_len
            )));
        }
        let ptr = dst.ptr_offset_bytes(byte_offset)?;
        self.arm_timing()?;
        // SAFETY: `ptr..ptr+byte_len` lies within live device buffer `dst`.
        let code =
            unsafe { (self.lease.apis.cu_memset_d8_async)(ptr, 0, byte_len, self.lease.stream) };
        if let Err(e) = self.lease.apis.check_cu(code, "cuMemsetD8Async") {
            return self.fail_and_poison(e);
        }
        Ok(())
    }

    /// Synchronous H2D upload (stream-ordered then synced so pageable host
    /// borrows are never read asynchronously after return!).
    pub fn upload_bytes(
        &mut self,
        dst: &mut RawDeviceBuf,
        dst_byte_offset: usize,
        src: &[u8],
    ) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.check_buf(dst, "upload_bytes.dst")?;
        if src.is_empty() {
            return Ok(());
        }
        let end = dst_byte_offset
            .checked_add(src.len())
            .ok_or_else(|| CudaError::Shape("upload_bytes offset overflow".into()))?;
        if end > dst.byte_len {
            return Err(CudaError::Shape(format!(
                "upload range {dst_byte_offset}..{end} exceeds device buffer {}",
                dst.byte_len
            )));
        }
        let dst_ptr = dst.ptr_offset_bytes(dst_byte_offset)?;
        // SAFETY: `dst_ptr..dst_ptr+src.len()` is live device memory and `src`
        // stays pinned on the stack until `cuStreamSynchronize` completes below
        // (no pageable asynchronous borrow ever escapes!).
        let code = unsafe {
            (self.lease.apis.cu_memcpy_htod_async)(
                dst_ptr,
                src.as_ptr().cast::<c_void>(),
                src.len(),
                self.lease.stream,
            )
        };
        if let Err(e) = self.lease.apis.check_cu(code, "cuMemcpyHtoDAsync_v2") {
            return self.fail_and_poison(e);
        }
        self.synchronize()?;
        self.counters.h2d_calls += 1;
        self.counters.h2d_bytes += src.len() as u64;
        Ok(())
    }

    /// Synchronous D2H download (fences stream before returning host slice).
    pub fn download_bytes(
        &mut self,
        src: &RawDeviceBuf,
        src_byte_offset: usize,
        dst: &mut [u8],
    ) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.check_buf(src, "download_bytes.src")?;
        if dst.is_empty() {
            return Ok(());
        }
        let end = src_byte_offset
            .checked_add(dst.len())
            .ok_or_else(|| CudaError::Shape("download_bytes offset overflow".into()))?;
        if end > src.byte_len {
            return Err(CudaError::Shape(format!(
                "download range {src_byte_offset}..{end} exceeds device buffer {}",
                src.byte_len
            )));
        }
        let src_ptr = src.ptr_offset_bytes(src_byte_offset)?;
        // SAFETY: `src_ptr..src_ptr+dst.len()` is live device memory and `dst`
        // stays valid until `synchronize()` completes immediately below.
        let code = unsafe {
            (self.lease.apis.cu_memcpy_dtoh_async)(
                dst.as_mut_ptr().cast::<c_void>(),
                src_ptr,
                dst.len(),
                self.lease.stream,
            )
        };
        if let Err(e) = self.lease.apis.check_cu(code, "cuMemcpyDtoHAsync_v2") {
            return self.fail_and_poison(e);
        }
        self.synchronize()?;
        self.counters.d2h_calls += 1;
        self.counters.d2h_bytes += dst.len() as u64;
        Ok(())
    }

    pub fn copy_d2d_bytes(
        &mut self,
        src: &RawDeviceBuf,
        src_byte_offset: usize,
        dst: &mut RawDeviceBuf,
        dst_byte_offset: usize,
        byte_len: usize,
    ) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.check_buf(src, "copy_d2d.src")?;
        self.check_buf(dst, "copy_d2d.dst")?;
        if byte_len == 0 {
            return Ok(());
        }
        let src_end = src_byte_offset
            .checked_add(byte_len)
            .ok_or_else(|| CudaError::Shape("copy_d2d src overflow".into()))?;
        let dst_end = dst_byte_offset
            .checked_add(byte_len)
            .ok_or_else(|| CudaError::Shape("copy_d2d dst overflow".into()))?;
        if src_end > src.byte_len || dst_end > dst.byte_len {
            return Err(CudaError::Shape("copy_d2d range out of bounds".into()));
        }
        let sp = src.ptr_offset_bytes(src_byte_offset)?;
        let dp = dst.ptr_offset_bytes(dst_byte_offset)?;
        self.arm_timing()?;
        // SAFETY: Both ranges are within live device allocations on this stream.
        let code =
            unsafe { (self.lease.apis.cu_memcpy_dtod_async)(dp, sp, byte_len, self.lease.stream) };
        if let Err(e) = self.lease.apis.check_cu(code, "cuMemcpyDtoDAsync_v2") {
            return self.fail_and_poison(e);
        }
        self.counters.d2d_calls += 1;
        self.counters.d2d_bytes += byte_len as u64;
        Ok(())
    }

    /// Upload `f64` slice to device buffer at `elem_offset`.
    pub fn upload_f64(
        &mut self,
        dst: &mut RawDeviceBuf,
        elem_offset: usize,
        src: &[f64],
    ) -> Result<(), CudaError> {
        let byte_off = elem_offset
            .checked_mul(8)
            .ok_or_else(|| CudaError::Shape("upload_f64 offset overflow".into()))?;
        let mut bytes = Vec::with_capacity(src.len().saturating_mul(8));
        for &v in src {
            bytes.extend_from_slice(&v.to_ne_bytes());
        }
        self.upload_bytes(dst, byte_off, &bytes)
    }

    /// Download `f64` slice from device buffer at `elem_offset`.
    pub fn download_f64(
        &mut self,
        src: &RawDeviceBuf,
        elem_offset: usize,
        dst: &mut [f64],
    ) -> Result<(), CudaError> {
        let byte_off = elem_offset
            .checked_mul(8)
            .ok_or_else(|| CudaError::Shape("download_f64 offset overflow".into()))?;
        let mut bytes = vec![0u8; dst.len().saturating_mul(8)];
        self.download_bytes(src, byte_off, &mut bytes)?;
        for (out, chunk) in dst.iter_mut().zip(bytes.as_chunks::<8>().0) {
            *out = f64::from_ne_bytes(*chunk);
        }
        Ok(())
    }

    /// Upload `u32` slice to device buffer at `elem_offset`.
    pub fn upload_u32(
        &mut self,
        dst: &mut RawDeviceBuf,
        elem_offset: usize,
        src: &[u32],
    ) -> Result<(), CudaError> {
        let byte_off = elem_offset
            .checked_mul(4)
            .ok_or_else(|| CudaError::Shape("upload_u32 offset overflow".into()))?;
        let mut bytes = Vec::with_capacity(src.len().saturating_mul(4));
        for &v in src {
            bytes.extend_from_slice(&v.to_ne_bytes());
        }
        self.upload_bytes(dst, byte_off, &bytes)
    }

    /// Download `u32` slice from device buffer at `elem_offset`.
    pub fn download_u32(
        &mut self,
        src: &RawDeviceBuf,
        elem_offset: usize,
        dst: &mut [u32],
    ) -> Result<(), CudaError> {
        let byte_off = elem_offset
            .checked_mul(4)
            .ok_or_else(|| CudaError::Shape("download_u32 offset overflow".into()))?;
        let mut bytes = vec![0u8; dst.len().saturating_mul(4)];
        self.download_bytes(src, byte_off, &mut bytes)?;
        for (out, chunk) in dst.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *out = u32::from_ne_bytes(*chunk);
        }
        Ok(())
    }

    /// Audited conversion of `Complex64` slice into interleaved binary64 `[re, im]`
    /// pairs (16 bytes, 8-byte aligned) and upload to device at `elem_offset`.
    /// Never performs an unchecked ABI cast of `num_complex::Complex64`.
    pub fn upload_c64(
        &mut self,
        dst: &mut RawDeviceBuf,
        elem_offset: usize,
        src: &[Complex64],
    ) -> Result<(), CudaError> {
        let byte_off = elem_offset
            .checked_mul(16)
            .ok_or_else(|| CudaError::Shape("upload_c64 offset overflow".into()))?;
        let mut bytes = Vec::with_capacity(src.len().saturating_mul(16));
        for z in src {
            bytes.extend_from_slice(&z.re.to_ne_bytes());
            bytes.extend_from_slice(&z.im.to_ne_bytes());
        }
        self.upload_bytes(dst, byte_off, &bytes)
    }

    /// Download interleaved binary64 `[re, im]` pairs from device at `elem_offset`
    /// and construct `Complex64` via audited element conversion.
    pub fn download_c64(
        &mut self,
        src: &RawDeviceBuf,
        elem_offset: usize,
        dst: &mut [Complex64],
    ) -> Result<(), CudaError> {
        let byte_off = elem_offset
            .checked_mul(16)
            .ok_or_else(|| CudaError::Shape("download_c64 offset overflow".into()))?;
        let mut bytes = vec![0u8; dst.len().saturating_mul(16)];
        self.download_bytes(src, byte_off, &mut bytes)?;
        for (out, chunk) in dst.iter_mut().zip(bytes.as_chunks::<16>().0) {
            let (re_bytes, im_bytes) = chunk.split_at(8);
            let re = f64::from_ne_bytes(re_bytes.try_into().expect("8-byte re"));
            let im = f64::from_ne_bytes(im_bytes.try_into().expect("8-byte im"));
            *out = Complex64::new(re, im);
        }
        Ok(())
    }

    fn ensure_scratch_buf(
        lease: &Arc<ContextLease>,
        slot: &mut Option<RawDeviceBuf>,
        byte_len: usize,
        label: &str,
    ) -> Result<CuDevicePtr, CudaError> {
        if let Some(buf) = slot.as_ref()
            && buf.byte_len >= byte_len
        {
            return Ok(buf.ptr);
        }
        // Drop old scratch first so its bytes are freed before admitting the larger one.
        *slot = None;
        if byte_len == 0 {
            return Ok(0);
        }
        {
            let mut b = lease.budget.lock().expect("budget lock");
            b.admit(byte_len as u64, label)?;
        }
        let mut ptr: CuDevicePtr = 0;
        // SAFETY: Caller has activated `lease.ctx`; `byte_len > 0`.
        let code = unsafe { (lease.apis.cu_mem_alloc)(&mut ptr, byte_len) };
        if let Err(e) = lease.apis.check_cu(code, "cuMemAlloc_v2(scratch)") {
            let mut b = lease.budget.lock().expect("budget lock");
            b.release(byte_len as u64);
            return Err(e);
        }
        *slot = Some(RawDeviceBuf {
            lease: Arc::clone(lease),
            ptr,
            byte_len,
        });
        Ok(ptr)
    }

    fn launch(
        &mut self,
        func: CuFunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: &mut [*mut c_void],
        op: &str,
    ) -> Result<(), CudaError> {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return Ok(());
        }
        self.arm_timing()?;
        // SAFETY: `func` is a live CUfunction from `self.module`, `params`
        // points to valid kernel parameter values matching the `.cu` signature,
        // and `self.lease.stream` is a live ordered stream on the active context.
        let code = unsafe {
            (self.lease.apis.cu_launch_kernel)(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                0,
                self.lease.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if let Err(e) = self.lease.apis.check_cu(code, op) {
            return self.fail_and_poison(e);
        }
        self.counters.kernel_calls += 1;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // cuFFT 3D batched Z2Z (strict FP64, unnormalized both ways, plan cache)
    // -----------------------------------------------------------------------

    fn get_or_build_fft_plan(
        &mut self,
        dims: [usize; 3],
        batch: usize,
    ) -> Result<(CufftHandleRaw, u64), CudaError> {
        self.ensure_healthy()?;
        if dims.contains(&0) || batch == 0 {
            return Err(CudaError::Shape(format!(
                "FFT dims {dims:?} and batch {batch} must be nonzero"
            )));
        }
        let key = FftPlanKey { dims, batch };
        if let Some(entry) = self.fft_plans.get(&key) {
            return Ok((entry.handle, entry.work_size));
        }
        let t0 = Instant::now();
        let n0 = checked_c_int(dims[0], "fft nx")?;
        let n1 = checked_c_int(dims[1], "fft ny")?;
        let n2 = checked_c_int(dims[2], "fft nz")?;
        let n_grid = dims[0]
            .checked_mul(dims[1])
            .and_then(|v| v.checked_mul(dims[2]))
            .ok_or_else(|| CudaError::Shape("FFT grid size overflow".into()))?;
        let dist = checked_c_int(n_grid, "fft dist")?;
        let batch_i = checked_c_int(batch, "fft batch")?;

        let mut handle: CufftHandleRaw = 0;
        // SAFETY: Active context, valid pointer.
        let c1 = unsafe { (self.lease.apis.cufft_create)(&mut handle) };
        if let Err(e) = self.lease.apis.check_cufft(c1, "cufftCreate") {
            return self.fail_and_poison(e);
        }
        // SAFETY: Bind plan to the session's ordered stream before execution.
        let c2 = unsafe { (self.lease.apis.cufft_set_stream)(handle, self.lease.stream) };
        if let Err(e) = self.lease.apis.check_cufft(c2, "cufftSetStream") {
            // SAFETY: Clean up plan handle.
            unsafe {
                let _ = (self.lease.apis.cufft_destroy)(handle);
            }
            return self.fail_and_poison(e);
        }

        let mut n = [n0, n1, n2];
        let mut inembed = [n0, n1, n2];
        let mut onembed = [n0, n1, n2];
        let mut work_size: usize = 0;
        // SAFETY: All pointers reference valid 3-element i32 arrays; handle is valid.
        let c3 = unsafe {
            (self.lease.apis.cufft_make_plan_many)(
                handle,
                3,
                n.as_mut_ptr(),
                inembed.as_mut_ptr(),
                1,
                dist,
                onembed.as_mut_ptr(),
                1,
                dist,
                CUFFT_Z2Z,
                batch_i,
                &mut work_size,
            )
        };
        if let Err(e) = self.lease.apis.check_cufft(c3, "cufftMakePlanMany") {
            // SAFETY: Destroy failed plan handle.
            unsafe {
                let _ = (self.lease.apis.cufft_destroy)(handle);
            }
            return self.fail_and_poison(e);
        }

        let ws = work_size as u64;
        if let Err(e) = self
            .lease
            .budget
            .lock()
            .expect("budget lock")
            .admit_fft_workspace(ws)
        {
            // SAFETY: Destroy plan whose workspace exceeded session budget.
            unsafe {
                let _ = (self.lease.apis.cufft_destroy)(handle);
            }
            return Err(e);
        }

        self.counters.plan_build_ms += t0.elapsed().as_secs_f64() * 1e3;
        self.fft_plans.insert(
            key,
            CachedFftPlan {
                handle,
                work_size: ws,
            },
        );
        Ok((handle, ws))
    }

    /// Pre-build & cache a 3D batched Z2Z cuFFT plan, returning its workspace bytes.
    pub fn fft_work_size(&mut self, dims: [usize; 3], batch: usize) -> Result<u64, CudaError> {
        let (_, ws) = self.get_or_build_fft_plan(dims, batch)?;
        Ok(ws)
    }

    /// In-place 3D batched Z2Z FFT.
    /// `inverse = true` -> `CUFFT_INVERSE` (unscaled `+i G.r`).
    /// `inverse = false` -> `CUFFT_FORWARD` (unscaled `-i G.r`; caller applies `1/N` once).
    pub fn fft_3d_z2z(
        &mut self,
        dims: [usize; 3],
        batch: usize,
        buf: &mut RawDeviceBuf,
        inverse: bool,
    ) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.check_buf(buf, "fft_3d_z2z.buf")?;
        let n_grid = dims[0]
            .checked_mul(dims[1])
            .and_then(|v| v.checked_mul(dims[2]))
            .ok_or_else(|| CudaError::Shape("FFT dims overflow".into()))?;
        let req_bytes = n_grid
            .checked_mul(batch)
            .and_then(|v| v.checked_mul(16))
            .ok_or_else(|| CudaError::Shape("FFT buffer size overflow".into()))?;
        if buf.byte_len < req_bytes {
            return Err(CudaError::Shape(format!(
                "FFT buffer has {} bytes, need at least {req_bytes} for dims={dims:?} batch={batch}",
                buf.byte_len
            )));
        }
        let (plan, _) = self.get_or_build_fft_plan(dims, batch)?;
        self.arm_timing()?;
        let ptr = buf.ptr() as *mut CuDoubleComplex;
        let dir = if inverse {
            CUFFT_INVERSE
        } else {
            CUFFT_FORWARD
        };
        // SAFETY: `plan` is bound to `self.lease.stream`; `ptr` points to at
        // least `n_grid * batch` 16-byte aligned `CuDoubleComplex` elements.
        let code = unsafe { (self.lease.apis.cufft_exec_z2z)(plan, ptr, ptr, dir) };
        if let Err(e) = self.lease.apis.check_cufft(code, "cufftExecZ2Z") {
            return self.fail_and_poison(e);
        }
        self.counters.fft_calls += 1;
        if inverse {
            self.counters.fft_inverse_calls += 1;
        } else {
            self.counters.fft_forward_calls += 1;
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // cuBLAS FP64 ZGEMM (strict CUBLAS_PEDANTIC_MATH)
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn zgemm(
        &mut self,
        op_a: BlasOp,
        op_b: BlasOp,
        m: usize,
        n: usize,
        k: usize,
        alpha: Complex64,
        a: &RawDeviceBuf,
        a_byte_offset: usize,
        lda: usize,
        b: &RawDeviceBuf,
        b_byte_offset: usize,
        ldb: usize,
        beta: Complex64,
        c: &mut RawDeviceBuf,
        c_byte_offset: usize,
        ldc: usize,
    ) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.check_buf(a, "zgemm.a")?;
        self.check_buf(b, "zgemm.b")?;
        self.check_buf(c, "zgemm.c")?;
        if !alpha.re.is_finite()
            || !alpha.im.is_finite()
            || !beta.re.is_finite()
            || !beta.im.is_finite()
        {
            return self.fail_and_poison(CudaError::NonFinite("zgemm scalar alpha/beta".into()));
        }
        if m == 0 || n == 0 {
            return Ok(());
        }
        let m_i = checked_c_int(m, "zgemm m")?;
        let n_i = checked_c_int(n, "zgemm n")?;
        let k_i = checked_c_int(k, "zgemm k")?;
        let lda_i = checked_c_int(lda.max(1), "zgemm lda")?;
        let ldb_i = checked_c_int(ldb.max(1), "zgemm ldb")?;
        let ldc_i = checked_c_int(ldc.max(1), "zgemm ldc")?;

        let a_ptr = a.ptr_offset_bytes(a_byte_offset)? as *const CuDoubleComplex;
        let b_ptr = b.ptr_offset_bytes(b_byte_offset)? as *const CuDoubleComplex;
        let c_ptr = c.ptr_offset_bytes(c_byte_offset)? as *mut CuDoubleComplex;

        let alpha_c = CuDoubleComplex {
            x: alpha.re,
            y: alpha.im,
        };
        let beta_c = CuDoubleComplex {
            x: beta.re,
            y: beta.im,
        };
        self.arm_timing()?;
        // SAFETY: Handle is stream-bound in `CUBLAS_PEDANTIC_MATH` mode; all
        // matrix ranges were validated by the safe facade; alpha/beta are host
        // pointers (cuBLAS default host pointer mode).
        let code = unsafe {
            (self.lease.apis.cublas_zgemm)(
                self.cublas,
                op_a.to_cublas(),
                op_b.to_cublas(),
                m_i,
                n_i,
                k_i,
                &alpha_c,
                a_ptr,
                lda_i,
                b_ptr,
                ldb_i,
                &beta_c,
                c_ptr,
                ldc_i,
            )
        };
        if let Err(e) = self.lease.apis.check_cublas(code, "cublasZgemm_v2") {
            return self.fail_and_poison(e);
        }
        self.counters.gemm_calls += 1;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // AOT FP64 Kernel Dispatchers (1:1 with frozen #333 contract)
    // -----------------------------------------------------------------------

    pub fn permute_f64_scatter(
        &mut self,
        src_plane: &RawDeviceBuf,
        dst_dense: &mut RawDeviceBuf,
        plane_offsets: &RawDeviceBuf,
        n: usize,
    ) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.check_buf(src_plane, "permute_scatter.src")?;
        self.check_buf(dst_dense, "permute_scatter.dst")?;
        self.check_buf(plane_offsets, "permute_scatter.offsets")?;
        if n == 0 {
            return Ok(());
        }
        let mut p_src = src_plane.ptr();
        let mut p_dst = dst_dense.ptr();
        let mut p_off = plane_offsets.ptr();
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 4] = [
            (&mut p_src as *mut CuDevicePtr).cast(),
            (&mut p_dst as *mut CuDevicePtr).cast(),
            (&mut p_off as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
        ];
        let g = blocks_1d(n_u64, 256)?;
        self.launch(
            self.kernels.k_permute_f64_scatter,
            (g, 1, 1),
            (256, 1, 1),
            &mut params,
            "k_permute_f64_scatter",
        )
    }

    pub fn permute_f64_gather(
        &mut self,
        src_dense: &RawDeviceBuf,
        dst_plane: &mut RawDeviceBuf,
        plane_offsets: &RawDeviceBuf,
        n: usize,
    ) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.check_buf(src_dense, "permute_gather.src")?;
        self.check_buf(dst_plane, "permute_gather.dst")?;
        self.check_buf(plane_offsets, "permute_gather.offsets")?;
        if n == 0 {
            return Ok(());
        }
        let mut p_src = src_dense.ptr();
        let mut p_dst = dst_plane.ptr();
        let mut p_off = plane_offsets.ptr();
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 4] = [
            (&mut p_src as *mut CuDevicePtr).cast(),
            (&mut p_dst as *mut CuDevicePtr).cast(),
            (&mut p_off as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
        ];
        let g = blocks_1d(n_u64, 256)?;
        self.launch(
            self.kernels.k_permute_f64_gather,
            (g, 1, 1),
            (256, 1, 1),
            &mut params,
            "k_permute_f64_gather",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn scatter_pw_to_fft_batch(
        &mut self,
        x: &RawDeviceBuf,
        x_byte_offset: usize,
        x_ld: usize,
        g_rows: usize,
        cols: usize,
        g_to_fft_linear: &RawDeviceBuf,
        fft_box: &mut RawDeviceBuf,
        n_grid: usize,
    ) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.check_buf(x, "scatter_pw.x")?;
        self.check_buf(g_to_fft_linear, "scatter_pw.g_to_fft")?;
        self.check_buf(fft_box, "scatter_pw.fft_box")?;
        if cols == 0 {
            return Ok(());
        }
        // Mandatory zero of ALL `n_grid * cols` entries before scatter!
        let box_bytes = n_grid
            .checked_mul(cols)
            .and_then(|v| v.checked_mul(16))
            .ok_or_else(|| CudaError::Shape("fft_box byte size overflow".into()))?;
        self.zero_bytes(fft_box, 0, box_bytes)?;
        if g_rows == 0 {
            return Ok(());
        }
        let mut p_x = x.ptr_offset_bytes(x_byte_offset)?;
        let mut x_ld_u64 = x_ld as u64;
        let mut g_u64 = g_rows as u64;
        let mut c_u64 = cols as u64;
        let mut p_map = g_to_fft_linear.ptr();
        let mut p_box = fft_box.ptr();
        let mut n_u64 = n_grid as u64;
        let mut params: [*mut c_void; 7] = [
            (&mut p_x as *mut CuDevicePtr).cast(),
            (&mut x_ld_u64 as *mut u64).cast(),
            (&mut g_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
            (&mut p_map as *mut CuDevicePtr).cast(),
            (&mut p_box as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
        ];
        let total = g_u64
            .checked_mul(c_u64)
            .ok_or_else(|| CudaError::Shape("scatter total overflow".into()))?;
        let g = blocks_1d(total, 256)?;
        self.launch(
            self.kernels.k_scatter_pw_to_fft_batch,
            (g, 1, 1),
            (256, 1, 1),
            &mut params,
            "k_scatter_pw_to_fft_batch",
        )
    }

    pub fn mul_real_potential_batch(
        &mut self,
        fft_box: &mut RawDeviceBuf,
        n_grid: usize,
        cols: usize,
        v_eff_dense: &RawDeviceBuf,
    ) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.check_buf(fft_box, "mul_veff.fft_box")?;
        self.check_buf(v_eff_dense, "mul_veff.v_eff")?;
        if n_grid == 0 || cols == 0 {
            return Ok(());
        }
        let mut p_box = fft_box.ptr();
        let mut n_u64 = n_grid as u64;
        let mut c_u64 = cols as u64;
        let mut p_v = v_eff_dense.ptr();
        let mut params: [*mut c_void; 4] = [
            (&mut p_box as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
            (&mut p_v as *mut CuDevicePtr).cast(),
        ];
        let total = n_u64
            .checked_mul(c_u64)
            .ok_or_else(|| CudaError::Shape("mul_veff total overflow".into()))?;
        let g = blocks_1d(total, 256)?;
        self.launch(
            self.kernels.k_mul_real_potential_batch,
            (g, 1, 1),
            (256, 1, 1),
            &mut params,
            "k_mul_real_potential_batch",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gather_fft_scale_add_kinetic_batch(
        &mut self,
        fft_box: &RawDeviceBuf,
        n_grid: usize,
        g_to_fft_linear: &RawDeviceBuf,
        inv_n: f64,
        kinetic: &RawDeviceBuf,
        x: &RawDeviceBuf,
        x_byte_offset: usize,
        x_ld: usize,
        out: &mut RawDeviceBuf,
        out_byte_offset: usize,
        out_ld: usize,
        g_rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.check_buf(fft_box, "gather_kin.fft_box")?;
        self.check_buf(g_to_fft_linear, "gather_kin.g_to_fft")?;
        self.check_buf(kinetic, "gather_kin.kinetic")?;
        self.check_buf(x, "gather_kin.x")?;
        self.check_buf(out, "gather_kin.out")?;
        if g_rows == 0 || cols == 0 {
            return Ok(());
        }
        let mut p_box = fft_box.ptr();
        let mut n_u64 = n_grid as u64;
        let mut p_map = g_to_fft_linear.ptr();
        let mut inv_n_v = inv_n;
        let mut p_kin = kinetic.ptr();
        let mut p_x = x.ptr_offset_bytes(x_byte_offset)?;
        let mut x_ld_u64 = x_ld as u64;
        let mut p_out = out.ptr_offset_bytes(out_byte_offset)?;
        let mut out_ld_u64 = out_ld as u64;
        let mut g_u64 = g_rows as u64;
        let mut c_u64 = cols as u64;
        let mut params: [*mut c_void; 11] = [
            (&mut p_box as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut p_map as *mut CuDevicePtr).cast(),
            (&mut inv_n_v as *mut f64).cast(),
            (&mut p_kin as *mut CuDevicePtr).cast(),
            (&mut p_x as *mut CuDevicePtr).cast(),
            (&mut x_ld_u64 as *mut u64).cast(),
            (&mut p_out as *mut CuDevicePtr).cast(),
            (&mut out_ld_u64 as *mut u64).cast(),
            (&mut g_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
        ];
        let total = g_u64
            .checked_mul(c_u64)
            .ok_or_else(|| CudaError::Shape("gather_kin total overflow".into()))?;
        let g = blocks_1d(total, 256)?;
        self.launch(
            self.kernels.k_gather_fft_scale_add_kinetic_batch,
            (g, 1, 1),
            (256, 1, 1),
            &mut params,
            "k_gather_fft_scale_add_kinetic_batch",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gather_fft_scale_axpy_batch(
        &mut self,
        fft_box: &RawDeviceBuf,
        n_grid: usize,
        g_to_fft_linear: &RawDeviceBuf,
        inv_n: f64,
        hx: &mut RawDeviceBuf,
        hx_byte_offset: usize,
        hx_ld: usize,
        g_rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.check_buf(fft_box, "gather_axpy.fft_box")?;
        self.check_buf(g_to_fft_linear, "gather_axpy.g_to_fft")?;
        self.check_buf(hx, "gather_axpy.hx")?;
        if g_rows == 0 || cols == 0 {
            return Ok(());
        }
        let mut p_box = fft_box.ptr();
        let mut n_u64 = n_grid as u64;
        let mut p_map = g_to_fft_linear.ptr();
        let mut inv_n_v = inv_n;
        let mut p_hx = hx.ptr_offset_bytes(hx_byte_offset)?;
        let mut hx_ld_u64 = hx_ld as u64;
        let mut g_u64 = g_rows as u64;
        let mut c_u64 = cols as u64;
        let mut params: [*mut c_void; 8] = [
            (&mut p_box as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut p_map as *mut CuDevicePtr).cast(),
            (&mut inv_n_v as *mut f64).cast(),
            (&mut p_hx as *mut CuDevicePtr).cast(),
            (&mut hx_ld_u64 as *mut u64).cast(),
            (&mut g_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
        ];
        let total = g_u64
            .checked_mul(c_u64)
            .ok_or_else(|| CudaError::Shape("gather_axpy total overflow".into()))?;
        let g = blocks_1d(total, 256)?;
        self.launch(
            self.kernels.k_gather_fft_scale_axpy_batch,
            (g, 1, 1),
            (256, 1, 1),
            &mut params,
            "k_gather_fft_scale_axpy_batch",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_block_diagonal_coupling(
        &mut self,
        u: &RawDeviceBuf,
        u_byte_offset: usize,
        u_ld: usize,
        w: &mut RawDeviceBuf,
        w_byte_offset: usize,
        w_ld: usize,
        cols: usize,
        atom_offsets: &RawDeviceBuf,
        atom_counts: &RawDeviceBuf,
        d_offsets: &RawDeviceBuf,
        d_values: &RawDeviceBuf,
        num_atoms: usize,
    ) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.check_buf(u, "coupling.u")?;
        self.check_buf(w, "coupling.w")?;
        self.check_buf(atom_offsets, "coupling.atom_offsets")?;
        self.check_buf(atom_counts, "coupling.atom_counts")?;
        self.check_buf(d_offsets, "coupling.d_offsets")?;
        self.check_buf(d_values, "coupling.d_values")?;
        if num_atoms == 0 || cols == 0 {
            return Ok(());
        }
        let mut p_u = u.ptr_offset_bytes(u_byte_offset)?;
        let mut u_ld_u64 = u_ld as u64;
        let mut p_w = w.ptr_offset_bytes(w_byte_offset)?;
        let mut w_ld_u64 = w_ld as u64;
        let mut c_u64 = cols as u64;
        let mut p_ao = atom_offsets.ptr();
        let mut p_ac = atom_counts.ptr();
        let mut p_do = d_offsets.ptr();
        let mut p_dv = d_values.ptr();
        let mut na_u64 = num_atoms as u64;
        let mut params: [*mut c_void; 10] = [
            (&mut p_u as *mut CuDevicePtr).cast(),
            (&mut u_ld_u64 as *mut u64).cast(),
            (&mut p_w as *mut CuDevicePtr).cast(),
            (&mut w_ld_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
            (&mut p_ao as *mut CuDevicePtr).cast(),
            (&mut p_ac as *mut CuDevicePtr).cast(),
            (&mut p_do as *mut CuDevicePtr).cast(),
            (&mut p_dv as *mut CuDevicePtr).cast(),
            (&mut na_u64 as *mut u64).cast(),
        ];
        let gx = u32::try_from(num_atoms)
            .map_err(|_| CudaError::Shape("num_atoms exceeds grid x limit".into()))?;
        let gy = u32::try_from(cols)
            .map_err(|_| CudaError::Shape("cols exceeds grid y limit".into()))?;
        self.launch(
            self.kernels.k_apply_block_diagonal_coupling,
            (gx, gy, 1),
            (64, 1, 1),
            &mut params,
            "k_apply_block_diagonal_coupling",
        )
    }

    pub fn accumulate_density_tile(
        &mut self,
        fft_box: &RawDeviceBuf,
        n_grid: usize,
        weights: &RawDeviceBuf,
        tile_cols: usize,
        volume: f64,
        rho_dense: &mut RawDeviceBuf,
    ) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.check_buf(fft_box, "accum_density.fft_box")?;
        self.check_buf(weights, "accum_density.weights")?;
        self.check_buf(rho_dense, "accum_density.rho_dense")?;
        if !volume.is_finite() || volume <= 0.0 {
            return Err(CudaError::Shape(format!("invalid cell volume {volume}")));
        }
        if n_grid == 0 || tile_cols == 0 {
            return Ok(());
        }
        let mut p_box = fft_box.ptr();
        let mut n_u64 = n_grid as u64;
        let mut p_w = weights.ptr();
        let mut tc_u64 = tile_cols as u64;
        let mut vol = volume;
        let mut p_rho = rho_dense.ptr();
        let mut params: [*mut c_void; 6] = [
            (&mut p_box as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut p_w as *mut CuDevicePtr).cast(),
            (&mut tc_u64 as *mut u64).cast(),
            (&mut vol as *mut f64).cast(),
            (&mut p_rho as *mut CuDevicePtr).cast(),
        ];
        let g = blocks_1d(n_u64, 256)?;
        self.launch(
            self.kernels.k_accumulate_density_tile,
            (g, 1, 1),
            (256, 1, 1),
            &mut params,
            "k_accumulate_density_tile",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn copy_columns_c64(
        &mut self,
        src: &RawDeviceBuf,
        src_byte_offset: usize,
        src_ld: usize,
        dst: &mut RawDeviceBuf,
        dst_byte_offset: usize,
        dst_ld: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.check_buf(src, "copy_cols.src")?;
        self.check_buf(dst, "copy_cols.dst")?;
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let mut p_s = src.ptr_offset_bytes(src_byte_offset)?;
        let mut s_ld = src_ld as u64;
        let mut p_d = dst.ptr_offset_bytes(dst_byte_offset)?;
        let mut d_ld = dst_ld as u64;
        let mut r_u64 = rows as u64;
        let mut c_u64 = cols as u64;
        let mut params: [*mut c_void; 6] = [
            (&mut p_s as *mut CuDevicePtr).cast(),
            (&mut s_ld as *mut u64).cast(),
            (&mut p_d as *mut CuDevicePtr).cast(),
            (&mut d_ld as *mut u64).cast(),
            (&mut r_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
        ];
        let g = blocks_1d(r_u64 * c_u64, 256)?;
        self.launch(
            self.kernels.k_copy_columns_c64,
            (g, 1, 1),
            (256, 1, 1),
            &mut params,
            "k_copy_columns_c64",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gather_columns_c64(
        &mut self,
        src: &RawDeviceBuf,
        src_byte_offset: usize,
        src_ld: usize,
        indices: &[u32],
        dst: &mut RawDeviceBuf,
        dst_byte_offset: usize,
        dst_ld: usize,
        rows: usize,
    ) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.check_buf(src, "gather_cols.src")?;
        self.check_buf(dst, "gather_cols.dst")?;
        let cols = indices.len();
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let idx_bytes = cols * 4;
        let p_idx = Self::ensure_scratch_buf(
            &self.lease,
            &mut self.scratch.stage_u32,
            idx_bytes,
            "scratch_stage_u32",
        )?;
        // SAFETY: Copy small column-index table to device scratch, then sync before returning.
        let code = unsafe {
            (self.lease.apis.cu_memcpy_htod_async)(
                p_idx,
                indices.as_ptr().cast::<c_void>(),
                idx_bytes,
                self.lease.stream,
            )
        };
        if let Err(e) = self
            .lease
            .apis
            .check_cu(code, "cuMemcpyHtoDAsync(gather_idx)")
        {
            return self.fail_and_poison(e);
        }
        self.counters.h2d_calls += 1;
        self.counters.h2d_bytes += idx_bytes as u64;

        let mut p_s = src.ptr_offset_bytes(src_byte_offset)?;
        let mut s_ld = src_ld as u64;
        let mut p_i = p_idx;
        let mut p_d = dst.ptr_offset_bytes(dst_byte_offset)?;
        let mut d_ld = dst_ld as u64;
        let mut r_u64 = rows as u64;
        let mut c_u64 = cols as u64;
        let mut params: [*mut c_void; 7] = [
            (&mut p_s as *mut CuDevicePtr).cast(),
            (&mut s_ld as *mut u64).cast(),
            (&mut p_i as *mut CuDevicePtr).cast(),
            (&mut p_d as *mut CuDevicePtr).cast(),
            (&mut d_ld as *mut u64).cast(),
            (&mut r_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
        ];
        let g = blocks_1d(r_u64 * c_u64, 256)?;
        self.launch(
            self.kernels.k_gather_columns_c64,
            (g, 1, 1),
            (256, 1, 1),
            &mut params,
            "k_gather_columns_c64",
        )?;
        // Fence because `indices` was a pageable host borrow.
        self.synchronize()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compact_scale_columns_c64(
        &mut self,
        src: &RawDeviceBuf,
        src_byte_offset: usize,
        src_ld: usize,
        dst: &mut RawDeviceBuf,
        dst_byte_offset: usize,
        dst_ld: usize,
        src_cols: &[u32],
        norms: &[f64],
        rows: usize,
    ) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.check_buf(src, "compact_scale.src")?;
        self.check_buf(dst, "compact_scale.dst")?;
        let kept = src_cols.len();
        if norms.len() != kept {
            return Err(CudaError::Shape(format!(
                "compact_scale src_cols len {} != norms len {}",
                kept,
                norms.len()
            )));
        }
        if rows == 0 || kept == 0 {
            return Ok(());
        }
        let p_sc = Self::ensure_scratch_buf(
            &self.lease,
            &mut self.scratch.stage_u32,
            kept * 4,
            "scratch_stage_u32",
        )?;
        let p_nrm = Self::ensure_scratch_buf(
            &self.lease,
            &mut self.scratch.stage_f64,
            kept * 8,
            "scratch_stage_f64",
        )?;
        // SAFETY: Stage `src_cols` and `norms`; synchronize before returning.
        let c1 = unsafe {
            (self.lease.apis.cu_memcpy_htod_async)(
                p_sc,
                src_cols.as_ptr().cast::<c_void>(),
                kept * 4,
                self.lease.stream,
            )
        };
        if let Err(e) = self.lease.apis.check_cu(c1, "cuMemcpyHtoDAsync(src_cols)") {
            return self.fail_and_poison(e);
        }
        // SAFETY: Valid device scratch pointer `p_nrm` of size >= kept * 8.
        let c2 = unsafe {
            (self.lease.apis.cu_memcpy_htod_async)(
                p_nrm,
                norms.as_ptr().cast::<c_void>(),
                kept * 8,
                self.lease.stream,
            )
        };
        if let Err(e) = self.lease.apis.check_cu(c2, "cuMemcpyHtoDAsync(norms)") {
            return self.fail_and_poison(e);
        }
        self.counters.h2d_calls += 2;
        self.counters.h2d_bytes += (kept * 12) as u64;

        let mut p_s = src.ptr_offset_bytes(src_byte_offset)?;
        let mut s_ld = src_ld as u64;
        let mut p_d = dst.ptr_offset_bytes(dst_byte_offset)?;
        let mut d_ld = dst_ld as u64;
        let mut p_cols = p_sc;
        let mut p_norms = p_nrm;
        let mut r_u64 = rows as u64;
        let mut k_u64 = kept as u64;
        let mut params: [*mut c_void; 8] = [
            (&mut p_s as *mut CuDevicePtr).cast(),
            (&mut s_ld as *mut u64).cast(),
            (&mut p_d as *mut CuDevicePtr).cast(),
            (&mut d_ld as *mut u64).cast(),
            (&mut p_cols as *mut CuDevicePtr).cast(),
            (&mut p_norms as *mut CuDevicePtr).cast(),
            (&mut r_u64 as *mut u64).cast(),
            (&mut k_u64 as *mut u64).cast(),
        ];
        let g = blocks_1d(r_u64 * k_u64, 256)?;
        self.launch(
            self.kernels.k_compact_scale_columns_c64,
            (g, 1, 1),
            (256, 1, 1),
            &mut params,
            "k_compact_scale_columns_c64",
        )?;
        self.synchronize()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn davidson_precondition_and_norm(
        &mut self,
        x: &RawDeviceBuf,
        x_byte_offset: usize,
        x_ld: usize,
        hx: &RawDeviceBuf,
        hx_byte_offset: usize,
        hx_ld: usize,
        diag: &RawDeviceBuf,
        eigenvalues: &[f64],
        safe_flags: &[u32],
        e_out: &mut RawDeviceBuf,
        e_byte_offset: usize,
        e_ld: usize,
        rows: usize,
    ) -> Result<Vec<f64>, CudaError> {
        self.ensure_healthy()?;
        self.check_buf(x, "precond.x")?;
        self.check_buf(hx, "precond.hx")?;
        self.check_buf(diag, "precond.diag")?;
        self.check_buf(e_out, "precond.e_out")?;
        let cols = eigenvalues.len();
        if safe_flags.len() != cols {
            return Err(CudaError::Shape(format!(
                "precond eigenvalues len {} != safe_flags len {}",
                cols,
                safe_flags.len()
            )));
        }
        if cols == 0 {
            return Ok(Vec::new());
        }
        if rows == 0 {
            return Ok(vec![0.0; cols]);
        }
        let p_ev = Self::ensure_scratch_buf(
            &self.lease,
            &mut self.scratch.stage_f64,
            cols * 8,
            "scratch_stage_f64",
        )?;
        let p_sf = Self::ensure_scratch_buf(
            &self.lease,
            &mut self.scratch.stage_u32,
            cols * 4,
            "scratch_stage_u32",
        )?;
        // SAFETY: Stage small `eigenvalues` and `safe_flags`; synchronized below.
        let c1 = unsafe {
            (self.lease.apis.cu_memcpy_htod_async)(
                p_ev,
                eigenvalues.as_ptr().cast::<c_void>(),
                cols * 8,
                self.lease.stream,
            )
        };
        if let Err(e) = self.lease.apis.check_cu(c1, "cuMemcpyHtoDAsync(evals)") {
            return self.fail_and_poison(e);
        }
        // SAFETY: Valid scratch buffer `p_sf` of size >= cols * 4.
        let c2 = unsafe {
            (self.lease.apis.cu_memcpy_htod_async)(
                p_sf,
                safe_flags.as_ptr().cast::<c_void>(),
                cols * 4,
                self.lease.stream,
            )
        };
        if let Err(e) = self
            .lease
            .apis
            .check_cu(c2, "cuMemcpyHtoDAsync(safe_flags)")
        {
            return self.fail_and_poison(e);
        }
        self.counters.h2d_calls += 2;
        self.counters.h2d_bytes += (cols * 12) as u64;

        let mut p_x = x.ptr_offset_bytes(x_byte_offset)?;
        let mut x_ld_u64 = x_ld as u64;
        let mut p_hx = hx.ptr_offset_bytes(hx_byte_offset)?;
        let mut hx_ld_u64 = hx_ld as u64;
        let mut p_diag = diag.ptr();
        let mut p_evals = p_ev;
        let mut p_safe = p_sf;
        let mut p_e = e_out.ptr_offset_bytes(e_byte_offset)?;
        let mut e_ld_u64 = e_ld as u64;
        let mut r_u64 = rows as u64;
        let mut c_u64 = cols as u64;
        let mut params: [*mut c_void; 11] = [
            (&mut p_x as *mut CuDevicePtr).cast(),
            (&mut x_ld_u64 as *mut u64).cast(),
            (&mut p_hx as *mut CuDevicePtr).cast(),
            (&mut hx_ld_u64 as *mut u64).cast(),
            (&mut p_diag as *mut CuDevicePtr).cast(),
            (&mut p_evals as *mut CuDevicePtr).cast(),
            (&mut p_safe as *mut CuDevicePtr).cast(),
            (&mut p_e as *mut CuDevicePtr).cast(),
            (&mut e_ld_u64 as *mut u64).cast(),
            (&mut r_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
        ];
        let g = blocks_1d(r_u64 * c_u64, 256)?;
        self.launch(
            self.kernels.k_davidson_precondition,
            (g, 1, 1),
            (256, 1, 1),
            &mut params,
            "k_davidson_precondition",
        )?;

        // Compute deterministic per-column norm^2 and synchronize (which also
        // fences the staged H2D borrows above).
        self.col_norm_sqr(e_out, e_byte_offset, e_ld, rows, cols)
    }

    pub fn col_axpy_c64(
        &mut self,
        y: &mut RawDeviceBuf,
        y_byte_offset: usize,
        x: &RawDeviceBuf,
        x_byte_offset: usize,
        alpha: Complex64,
        rows: usize,
    ) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.check_buf(y, "col_axpy.y")?;
        self.check_buf(x, "col_axpy.x")?;
        if rows == 0 {
            return Ok(());
        }
        let mut p_y = y.ptr_offset_bytes(y_byte_offset)?;
        let mut p_x = x.ptr_offset_bytes(x_byte_offset)?;
        let mut ar = alpha.re;
        let mut ai = alpha.im;
        let mut r_u64 = rows as u64;
        let mut params: [*mut c_void; 5] = [
            (&mut p_y as *mut CuDevicePtr).cast(),
            (&mut p_x as *mut CuDevicePtr).cast(),
            (&mut ar as *mut f64).cast(),
            (&mut ai as *mut f64).cast(),
            (&mut r_u64 as *mut u64).cast(),
        ];
        let g = blocks_1d(r_u64, 256)?;
        self.launch(
            self.kernels.k_col_axpy_c64,
            (g, 1, 1),
            (256, 1, 1),
            &mut params,
            "k_col_axpy_c64",
        )
    }

    // -----------------------------------------------------------------------
    // Deterministic two-stage fixed-tree reductions
    // -----------------------------------------------------------------------

    fn finalize_cols_f64(
        &mut self,
        blocks_per_col: u32,
        cols: usize,
    ) -> Result<Vec<f64>, CudaError> {
        let p_partials = self
            .scratch
            .partials_f64
            .as_ref()
            .expect("partials allocated")
            .ptr();
        let p_out = Self::ensure_scratch_buf(
            &self.lease,
            &mut self.scratch.out_f64,
            cols * 8,
            "scratch_out_f64",
        )?;
        let mut pp = p_partials;
        let mut bpc = blocks_per_col;
        let mut c_u64 = cols as u64;
        let mut po = p_out;
        let mut params: [*mut c_void; 4] = [
            (&mut pp as *mut CuDevicePtr).cast(),
            (&mut bpc as *mut u32).cast(),
            (&mut c_u64 as *mut u64).cast(),
            (&mut po as *mut CuDevicePtr).cast(),
        ];
        let gx = u32::try_from(cols)
            .map_err(|_| CudaError::Shape("cols exceeds grid x limit".into()))?;
        self.launch(
            self.kernels.k_reduce_cols_finalize_f64,
            (gx, 1, 1),
            (REDUCE_BLOCK, 1, 1),
            &mut params,
            "k_reduce_cols_finalize_f64",
        )?;
        let mut host = vec![0.0f64; cols];
        // SAFETY: `p_out` holds `cols` f64 values; synced immediately below.
        let code = unsafe {
            (self.lease.apis.cu_memcpy_dtoh_async)(
                host.as_mut_ptr().cast::<c_void>(),
                p_out,
                cols * 8,
                self.lease.stream,
            )
        };
        if let Err(e) = self
            .lease
            .apis
            .check_cu(code, "cuMemcpyDtoHAsync(reduce_cols)")
        {
            return self.fail_and_poison(e);
        }
        self.synchronize()?;
        self.counters.d2h_calls += 1;
        self.counters.d2h_bytes += (cols * 8) as u64;
        Ok(host)
    }

    pub fn col_norm_sqr(
        &mut self,
        mat: &RawDeviceBuf,
        byte_offset: usize,
        ld: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f64>, CudaError> {
        self.ensure_healthy()?;
        self.check_buf(mat, "col_norm_sqr.mat")?;
        if cols == 0 {
            return Ok(Vec::new());
        }
        if rows == 0 {
            return Ok(vec![0.0; cols]);
        }
        let bpc = reduce_blocks(rows as u64);
        let p_partials = Self::ensure_scratch_buf(
            &self.lease,
            &mut self.scratch.partials_f64,
            cols * bpc as usize * 8,
            "scratch_partials_f64",
        )?;
        let mut p_m = mat.ptr_offset_bytes(byte_offset)?;
        let mut ld_u64 = ld as u64;
        let mut r_u64 = rows as u64;
        let mut c_u64 = cols as u64;
        let mut pp = p_partials;
        let mut bpc_v = bpc;
        let mut params: [*mut c_void; 6] = [
            (&mut p_m as *mut CuDevicePtr).cast(),
            (&mut ld_u64 as *mut u64).cast(),
            (&mut r_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
            (&mut pp as *mut CuDevicePtr).cast(),
            (&mut bpc_v as *mut u32).cast(),
        ];
        let gy = u32::try_from(cols)
            .map_err(|_| CudaError::Shape("cols exceeds grid y limit".into()))?;
        self.launch(
            self.kernels.k_col_norm_sqr_stage1,
            (bpc, gy, 1),
            (REDUCE_BLOCK, 1, 1),
            &mut params,
            "k_col_norm_sqr_stage1",
        )?;
        self.finalize_cols_f64(bpc, cols)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn residual_norm_sqr(
        &mut self,
        x: &RawDeviceBuf,
        x_byte_offset: usize,
        x_ld: usize,
        hx: &RawDeviceBuf,
        hx_byte_offset: usize,
        hx_ld: usize,
        evals: &[f64],
        rows: usize,
    ) -> Result<Vec<f64>, CudaError> {
        self.ensure_healthy()?;
        self.check_buf(x, "residual_norm_sqr.x")?;
        self.check_buf(hx, "residual_norm_sqr.hx")?;
        let cols = evals.len();
        if cols == 0 {
            return Ok(Vec::new());
        }
        if rows == 0 {
            return Ok(vec![0.0; cols]);
        }
        let p_ev = Self::ensure_scratch_buf(
            &self.lease,
            &mut self.scratch.stage_f64,
            cols * 8,
            "scratch_stage_f64",
        )?;
        // SAFETY: Stage small `evals` vector; finalized via sync in `finalize_cols_f64`.
        let code = unsafe {
            (self.lease.apis.cu_memcpy_htod_async)(
                p_ev,
                evals.as_ptr().cast::<c_void>(),
                cols * 8,
                self.lease.stream,
            )
        };
        if let Err(e) = self.lease.apis.check_cu(code, "cuMemcpyHtoDAsync(evals)") {
            return self.fail_and_poison(e);
        }
        self.counters.h2d_calls += 1;
        self.counters.h2d_bytes += (cols * 8) as u64;

        let bpc = reduce_blocks(rows as u64);
        let p_partials = Self::ensure_scratch_buf(
            &self.lease,
            &mut self.scratch.partials_f64,
            cols * bpc as usize * 8,
            "scratch_partials_f64",
        )?;
        let mut p_x = x.ptr_offset_bytes(x_byte_offset)?;
        let mut x_ld_u64 = x_ld as u64;
        let mut p_hx = hx.ptr_offset_bytes(hx_byte_offset)?;
        let mut hx_ld_u64 = hx_ld as u64;
        let mut p_e = p_ev;
        let mut r_u64 = rows as u64;
        let mut c_u64 = cols as u64;
        let mut pp = p_partials;
        let mut bpc_v = bpc;
        let mut params: [*mut c_void; 9] = [
            (&mut p_x as *mut CuDevicePtr).cast(),
            (&mut x_ld_u64 as *mut u64).cast(),
            (&mut p_hx as *mut CuDevicePtr).cast(),
            (&mut hx_ld_u64 as *mut u64).cast(),
            (&mut p_e as *mut CuDevicePtr).cast(),
            (&mut r_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
            (&mut pp as *mut CuDevicePtr).cast(),
            (&mut bpc_v as *mut u32).cast(),
        ];
        let gy = u32::try_from(cols)
            .map_err(|_| CudaError::Shape("cols exceeds grid y limit".into()))?;
        self.launch(
            self.kernels.k_residual_norm_sqr_stage1,
            (bpc, gy, 1),
            (REDUCE_BLOCK, 1, 1),
            &mut params,
            "k_residual_norm_sqr_stage1",
        )?;
        self.finalize_cols_f64(bpc, cols)
    }

    pub fn weighted_diag_expectation(
        &mut self,
        x: &RawDeviceBuf,
        x_byte_offset: usize,
        x_ld: usize,
        diag: &RawDeviceBuf,
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f64>, CudaError> {
        self.ensure_healthy()?;
        self.check_buf(x, "weighted_diag.x")?;
        self.check_buf(diag, "weighted_diag.diag")?;
        if cols == 0 {
            return Ok(Vec::new());
        }
        if rows == 0 {
            return Ok(vec![0.0; cols]);
        }
        let bpc = reduce_blocks(rows as u64);
        let p_partials = Self::ensure_scratch_buf(
            &self.lease,
            &mut self.scratch.partials_f64,
            cols * bpc as usize * 8,
            "scratch_partials_f64",
        )?;
        let mut p_x = x.ptr_offset_bytes(x_byte_offset)?;
        let mut x_ld_u64 = x_ld as u64;
        let mut p_d = diag.ptr();
        let mut r_u64 = rows as u64;
        let mut c_u64 = cols as u64;
        let mut pp = p_partials;
        let mut bpc_v = bpc;
        let mut params: [*mut c_void; 7] = [
            (&mut p_x as *mut CuDevicePtr).cast(),
            (&mut x_ld_u64 as *mut u64).cast(),
            (&mut p_d as *mut CuDevicePtr).cast(),
            (&mut r_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
            (&mut pp as *mut CuDevicePtr).cast(),
            (&mut bpc_v as *mut u32).cast(),
        ];
        let gy = u32::try_from(cols)
            .map_err(|_| CudaError::Shape("cols exceeds grid y limit".into()))?;
        self.launch(
            self.kernels.k_weighted_diag_expectation_stage1,
            (bpc, gy, 1),
            (REDUCE_BLOCK, 1, 1),
            &mut params,
            "k_weighted_diag_expectation_stage1",
        )?;
        self.finalize_cols_f64(bpc, cols)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn col_real_inner_product(
        &mut self,
        a: &RawDeviceBuf,
        a_byte_offset: usize,
        a_ld: usize,
        b: &RawDeviceBuf,
        b_byte_offset: usize,
        b_ld: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f64>, CudaError> {
        self.ensure_healthy()?;
        self.check_buf(a, "col_real_ip.a")?;
        self.check_buf(b, "col_real_ip.b")?;
        if cols == 0 {
            return Ok(Vec::new());
        }
        if rows == 0 {
            return Ok(vec![0.0; cols]);
        }
        let bpc = reduce_blocks(rows as u64);
        let p_partials = Self::ensure_scratch_buf(
            &self.lease,
            &mut self.scratch.partials_f64,
            cols * bpc as usize * 8,
            "scratch_partials_f64",
        )?;
        let mut p_a = a.ptr_offset_bytes(a_byte_offset)?;
        let mut a_ld_u64 = a_ld as u64;
        let mut p_b = b.ptr_offset_bytes(b_byte_offset)?;
        let mut b_ld_u64 = b_ld as u64;
        let mut r_u64 = rows as u64;
        let mut c_u64 = cols as u64;
        let mut pp = p_partials;
        let mut bpc_v = bpc;
        let mut params: [*mut c_void; 8] = [
            (&mut p_a as *mut CuDevicePtr).cast(),
            (&mut a_ld_u64 as *mut u64).cast(),
            (&mut p_b as *mut CuDevicePtr).cast(),
            (&mut b_ld_u64 as *mut u64).cast(),
            (&mut r_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
            (&mut pp as *mut CuDevicePtr).cast(),
            (&mut bpc_v as *mut u32).cast(),
        ];
        let gy = u32::try_from(cols)
            .map_err(|_| CudaError::Shape("cols exceeds grid y limit".into()))?;
        self.launch(
            self.kernels.k_col_real_inner_product_stage1,
            (bpc, gy, 1),
            (REDUCE_BLOCK, 1, 1),
            &mut params,
            "k_col_real_inner_product_stage1",
        )?;
        self.finalize_cols_f64(bpc, cols)
    }

    pub fn col_dot_c64(
        &mut self,
        a: &RawDeviceBuf,
        a_byte_offset: usize,
        b: &RawDeviceBuf,
        b_byte_offset: usize,
        rows: usize,
    ) -> Result<Complex64, CudaError> {
        self.ensure_healthy()?;
        self.check_buf(a, "col_dot_c64.a")?;
        self.check_buf(b, "col_dot_c64.b")?;
        if rows == 0 {
            return Ok(Complex64::new(0.0, 0.0));
        }
        let blocks = reduce_blocks(rows as u64);
        let p_partials = Self::ensure_scratch_buf(
            &self.lease,
            &mut self.scratch.partials_c64,
            blocks as usize * 16,
            "scratch_partials_c64",
        )?;
        let p_out = Self::ensure_scratch_buf(
            &self.lease,
            &mut self.scratch.out_c64,
            16,
            "scratch_out_c64",
        )?;
        let mut p_a = a.ptr_offset_bytes(a_byte_offset)?;
        let mut p_b = b.ptr_offset_bytes(b_byte_offset)?;
        let mut r_u64 = rows as u64;
        let mut pp = p_partials;
        let mut params1: [*mut c_void; 4] = [
            (&mut p_a as *mut CuDevicePtr).cast(),
            (&mut p_b as *mut CuDevicePtr).cast(),
            (&mut r_u64 as *mut u64).cast(),
            (&mut pp as *mut CuDevicePtr).cast(),
        ];
        self.launch(
            self.kernels.k_col_dot_c64_stage1,
            (blocks, 1, 1),
            (REDUCE_BLOCK, 1, 1),
            &mut params1,
            "k_col_dot_c64_stage1",
        )?;
        let mut blk_v = blocks;
        let mut po = p_out;
        let mut params2: [*mut c_void; 3] = [
            (&mut pp as *mut CuDevicePtr).cast(),
            (&mut blk_v as *mut u32).cast(),
            (&mut po as *mut CuDevicePtr).cast(),
        ];
        self.launch(
            self.kernels.k_reduce_finalize_c64,
            (1, 1, 1),
            (REDUCE_BLOCK, 1, 1),
            &mut params2,
            "k_reduce_finalize_c64",
        )?;
        let mut out = CuDoubleComplex::default();
        // SAFETY: `p_out` holds 16 bytes; synchronized immediately below.
        let code = unsafe {
            (self.lease.apis.cu_memcpy_dtoh_async)(
                (&mut out as *mut CuDoubleComplex).cast::<c_void>(),
                p_out,
                16,
                self.lease.stream,
            )
        };
        if let Err(e) = self
            .lease
            .apis
            .check_cu(code, "cuMemcpyDtoHAsync(col_dot_c64)")
        {
            return self.fail_and_poison(e);
        }
        self.synchronize()?;
        self.counters.d2h_calls += 1;
        self.counters.d2h_bytes += 16;
        Ok(Complex64::new(out.x, out.y))
    }

    pub fn sum_f64(&mut self, a: &RawDeviceBuf, n: usize) -> Result<f64, CudaError> {
        self.ensure_healthy()?;
        self.check_buf(a, "sum_f64.a")?;
        if n == 0 {
            return Ok(0.0);
        }
        let blocks = reduce_blocks(n as u64);
        let p_partials = Self::ensure_scratch_buf(
            &self.lease,
            &mut self.scratch.partials_f64,
            blocks as usize * 8,
            "scratch_partials_f64",
        )?;
        let mut p_a = a.ptr();
        let mut n_u64 = n as u64;
        let mut pp = p_partials;
        let mut params: [*mut c_void; 3] = [
            (&mut p_a as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut pp as *mut CuDevicePtr).cast(),
        ];
        self.launch(
            self.kernels.k_sum_f64_stage1,
            (blocks, 1, 1),
            (REDUCE_BLOCK, 1, 1),
            &mut params,
            "k_sum_f64_stage1",
        )?;
        let out = self.finalize_cols_f64(blocks, 1)?;
        Ok(out[0])
    }

    pub fn dot_f64(
        &mut self,
        a: &RawDeviceBuf,
        b: &RawDeviceBuf,
        n: usize,
    ) -> Result<f64, CudaError> {
        self.ensure_healthy()?;
        self.check_buf(a, "dot_f64.a")?;
        self.check_buf(b, "dot_f64.b")?;
        if n == 0 {
            return Ok(0.0);
        }
        let blocks = reduce_blocks(n as u64);
        let p_partials = Self::ensure_scratch_buf(
            &self.lease,
            &mut self.scratch.partials_f64,
            blocks as usize * 8,
            "scratch_partials_f64",
        )?;
        let mut p_a = a.ptr();
        let mut p_b = b.ptr();
        let mut n_u64 = n as u64;
        let mut pp = p_partials;
        let mut params: [*mut c_void; 4] = [
            (&mut p_a as *mut CuDevicePtr).cast(),
            (&mut p_b as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut pp as *mut CuDevicePtr).cast(),
        ];
        self.launch(
            self.kernels.k_dot_f64_stage1,
            (blocks, 1, 1),
            (REDUCE_BLOCK, 1, 1),
            &mut params,
            "k_dot_f64_stage1",
        )?;
        let out = self.finalize_cols_f64(blocks, 1)?;
        Ok(out[0])
    }

    pub fn weighted_norm_sqr_c64(
        &mut self,
        a: &RawDeviceBuf,
        w: &RawDeviceBuf,
        n: usize,
    ) -> Result<f64, CudaError> {
        self.ensure_healthy()?;
        self.check_buf(a, "weighted_norm_sqr_c64.a")?;
        self.check_buf(w, "weighted_norm_sqr_c64.w")?;
        if n == 0 {
            return Ok(0.0);
        }
        let blocks = reduce_blocks(n as u64);
        let p_partials = Self::ensure_scratch_buf(
            &self.lease,
            &mut self.scratch.partials_f64,
            blocks as usize * 8,
            "scratch_partials_f64",
        )?;
        let mut p_a = a.ptr();
        let mut p_w = w.ptr();
        let mut n_u64 = n as u64;
        let mut pp = p_partials;
        let mut params: [*mut c_void; 4] = [
            (&mut p_a as *mut CuDevicePtr).cast(),
            (&mut p_w as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut pp as *mut CuDevicePtr).cast(),
        ];
        self.launch(
            self.kernels.k_weighted_norm_sqr_c64_stage1,
            (blocks, 1, 1),
            (REDUCE_BLOCK, 1, 1),
            &mut params,
            "k_weighted_norm_sqr_c64_stage1",
        )?;
        let out = self.finalize_cols_f64(blocks, 1)?;
        Ok(out[0])
    }

    pub fn check_all_finite_c64(
        &mut self,
        mat: &RawDeviceBuf,
        byte_offset: usize,
        ld: usize,
        rows: usize,
        cols: usize,
    ) -> Result<bool, CudaError> {
        self.ensure_healthy()?;
        self.check_buf(mat, "check_finite_c64.mat")?;
        if rows == 0 || cols == 0 {
            return Ok(true);
        }
        let p_flag = Self::ensure_scratch_buf(
            &self.lease,
            &mut self.scratch.flag_u32,
            4,
            "scratch_flag_u32",
        )?;
        // SAFETY: Zero 4-byte flag on stream.
        let c0 = unsafe { (self.lease.apis.cu_memset_d8_async)(p_flag, 0, 4, self.lease.stream) };
        if let Err(e) = self.lease.apis.check_cu(c0, "cuMemsetD8Async(flag)") {
            return self.fail_and_poison(e);
        }
        let mut p_m = mat.ptr_offset_bytes(byte_offset)?;
        let mut ld_u64 = ld as u64;
        let mut r_u64 = rows as u64;
        let mut c_u64 = cols as u64;
        let mut pf = p_flag;
        let mut params: [*mut c_void; 5] = [
            (&mut p_m as *mut CuDevicePtr).cast(),
            (&mut ld_u64 as *mut u64).cast(),
            (&mut r_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
            (&mut pf as *mut CuDevicePtr).cast(),
        ];
        let g = blocks_1d(r_u64 * c_u64, 256)?;
        self.launch(
            self.kernels.k_check_finite_c64,
            (g, 1, 1),
            (256, 1, 1),
            &mut params,
            "k_check_finite_c64",
        )?;
        let mut flag: u32 = 0;
        // SAFETY: Copy 4-byte flag back and sync.
        let c1 = unsafe {
            (self.lease.apis.cu_memcpy_dtoh_async)(
                (&mut flag as *mut u32).cast::<c_void>(),
                p_flag,
                4,
                self.lease.stream,
            )
        };
        if let Err(e) = self.lease.apis.check_cu(c1, "cuMemcpyDtoHAsync(flag)") {
            return self.fail_and_poison(e);
        }
        self.synchronize()?;
        self.counters.d2h_calls += 1;
        self.counters.d2h_bytes += 4;
        Ok(flag == 0)
    }

    pub fn check_all_finite_f64(
        &mut self,
        buf: &RawDeviceBuf,
        n: usize,
    ) -> Result<bool, CudaError> {
        self.ensure_healthy()?;
        self.check_buf(buf, "check_finite_f64.buf")?;
        if n == 0 {
            return Ok(true);
        }
        let p_flag = Self::ensure_scratch_buf(
            &self.lease,
            &mut self.scratch.flag_u32,
            4,
            "scratch_flag_u32",
        )?;
        // SAFETY: Zero 4-byte flag on stream.
        let c0 = unsafe { (self.lease.apis.cu_memset_d8_async)(p_flag, 0, 4, self.lease.stream) };
        if let Err(e) = self.lease.apis.check_cu(c0, "cuMemsetD8Async(flag)") {
            return self.fail_and_poison(e);
        }
        let mut p_b = buf.ptr();
        let mut n_u64 = n as u64;
        let mut pf = p_flag;
        let mut params: [*mut c_void; 3] = [
            (&mut p_b as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut pf as *mut CuDevicePtr).cast(),
        ];
        let g = blocks_1d(n_u64, 256)?;
        self.launch(
            self.kernels.k_check_finite_f64,
            (g, 1, 1),
            (256, 1, 1),
            &mut params,
            "k_check_finite_f64",
        )?;
        let mut flag: u32 = 0;
        // SAFETY: Copy 4-byte flag back and sync.
        let c1 = unsafe {
            (self.lease.apis.cu_memcpy_dtoh_async)(
                (&mut flag as *mut u32).cast::<c_void>(),
                p_flag,
                4,
                self.lease.stream,
            )
        };
        if let Err(e) = self.lease.apis.check_cu(c1, "cuMemcpyDtoHAsync(flag)") {
            return self.fail_and_poison(e);
        }
        self.synchronize()?;
        self.counters.d2h_calls += 1;
        self.counters.d2h_bytes += 4;
        Ok(flag == 0)
    }

    // -----------------------------------------------------------------------
    // Spectral PBE & Hartree kernels
    // -----------------------------------------------------------------------

    pub fn real_to_complex(
        &mut self,
        src: &RawDeviceBuf,
        dst: &mut RawDeviceBuf,
        n: usize,
    ) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.check_buf(src, "real_to_complex.src")?;
        self.check_buf(dst, "real_to_complex.dst")?;
        if n == 0 {
            return Ok(());
        }
        let mut p_s = src.ptr();
        let mut p_d = dst.ptr();
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 3] = [
            (&mut p_s as *mut CuDevicePtr).cast(),
            (&mut p_d as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
        ];
        let g = blocks_1d(n_u64, 256)?;
        self.launch(
            self.kernels.k_real_to_complex,
            (g, 1, 1),
            (256, 1, 1),
            &mut params,
            "k_real_to_complex",
        )
    }

    pub fn scale_c64(
        &mut self,
        buf: &mut RawDeviceBuf,
        n: usize,
        scale: f64,
    ) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.check_buf(buf, "scale_c64.buf")?;
        if n == 0 {
            return Ok(());
        }
        let mut p_b = buf.ptr();
        let mut n_u64 = n as u64;
        let mut sc = scale;
        let mut params: [*mut c_void; 3] = [
            (&mut p_b as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut sc as *mut f64).cast(),
        ];
        let g = blocks_1d(n_u64, 256)?;
        self.launch(
            self.kernels.k_scale_c64,
            (g, 1, 1),
            (256, 1, 1),
            &mut params,
            "k_scale_c64",
        )
    }

    pub fn apply_coulomb_g(
        &mut self,
        rho_g: &RawDeviceBuf,
        coulomb: &RawDeviceBuf,
        vh_g: &mut RawDeviceBuf,
        n: usize,
    ) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.check_buf(rho_g, "apply_coulomb.rho_g")?;
        self.check_buf(coulomb, "apply_coulomb.coulomb")?;
        self.check_buf(vh_g, "apply_coulomb.vh_g")?;
        if n == 0 {
            return Ok(());
        }
        let mut p_r = rho_g.ptr();
        let mut p_c = coulomb.ptr();
        let mut p_v = vh_g.ptr();
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 4] = [
            (&mut p_r as *mut CuDevicePtr).cast(),
            (&mut p_c as *mut CuDevicePtr).cast(),
            (&mut p_v as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
        ];
        let g = blocks_1d(n_u64, 256)?;
        self.launch(
            self.kernels.k_apply_coulomb_g,
            (g, 1, 1),
            (256, 1, 1),
            &mut params,
            "k_apply_coulomb_g",
        )
    }

    pub fn complex_to_real_f64(
        &mut self,
        src: &RawDeviceBuf,
        dst: &mut RawDeviceBuf,
        n: usize,
    ) -> Result<f64, CudaError> {
        self.ensure_healthy()?;
        self.check_buf(src, "complex_to_real.src")?;
        self.check_buf(dst, "complex_to_real.dst")?;
        if n == 0 {
            return Ok(0.0);
        }
        let blocks = reduce_blocks(n as u64);
        let p_partials = Self::ensure_scratch_buf(
            &self.lease,
            &mut self.scratch.partials_f64,
            blocks as usize * 8,
            "scratch_partials_f64",
        )?;
        let p_out =
            Self::ensure_scratch_buf(&self.lease, &mut self.scratch.out_f64, 8, "scratch_out_f64")?;
        let mut p_s = src.ptr();
        let mut p_d = dst.ptr();
        let mut n_u64 = n as u64;
        let mut pp = p_partials;
        let mut params1: [*mut c_void; 4] = [
            (&mut p_s as *mut CuDevicePtr).cast(),
            (&mut p_d as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut pp as *mut CuDevicePtr).cast(),
        ];
        self.launch(
            self.kernels.k_complex_to_real_f64_stage1,
            (blocks, 1, 1),
            (REDUCE_BLOCK, 1, 1),
            &mut params1,
            "k_complex_to_real_f64_stage1",
        )?;
        let mut blk_v = blocks;
        let mut po = p_out;
        let mut params2: [*mut c_void; 3] = [
            (&mut pp as *mut CuDevicePtr).cast(),
            (&mut blk_v as *mut u32).cast(),
            (&mut po as *mut CuDevicePtr).cast(),
        ];
        self.launch(
            self.kernels.k_reduce_max_finalize_f64,
            (1, 1, 1),
            (REDUCE_BLOCK, 1, 1),
            &mut params2,
            "k_reduce_max_finalize_f64",
        )?;
        let mut max_im = 0.0f64;
        // SAFETY: `p_out` holds 8 bytes; synced immediately below.
        let code = unsafe {
            (self.lease.apis.cu_memcpy_dtoh_async)(
                (&mut max_im as *mut f64).cast::<c_void>(),
                p_out,
                8,
                self.lease.stream,
            )
        };
        if let Err(e) = self.lease.apis.check_cu(code, "cuMemcpyDtoHAsync(max_im)") {
            return self.fail_and_poison(e);
        }
        self.synchronize()?;
        self.counters.d2h_calls += 1;
        self.counters.d2h_bytes += 8;
        Ok(max_im)
    }

    pub fn add_f64(
        &mut self,
        a: &RawDeviceBuf,
        b: &RawDeviceBuf,
        out: &mut RawDeviceBuf,
        n: usize,
    ) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.check_buf(a, "add_f64.a")?;
        self.check_buf(b, "add_f64.b")?;
        self.check_buf(out, "add_f64.out")?;
        if n == 0 {
            return Ok(());
        }
        let mut p_a = a.ptr();
        let mut p_b = b.ptr();
        let mut p_o = out.ptr();
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 4] = [
            (&mut p_a as *mut CuDevicePtr).cast(),
            (&mut p_b as *mut CuDevicePtr).cast(),
            (&mut p_o as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
        ];
        let g = blocks_1d(n_u64, 256)?;
        self.launch(
            self.kernels.k_add_f64,
            (g, 1, 1),
            (256, 1, 1),
            &mut params,
            "k_add_f64",
        )
    }

    pub fn sub_f64(
        &mut self,
        a: &RawDeviceBuf,
        b: &RawDeviceBuf,
        out: &mut RawDeviceBuf,
        n: usize,
    ) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.check_buf(a, "sub_f64.a")?;
        self.check_buf(b, "sub_f64.b")?;
        self.check_buf(out, "sub_f64.out")?;
        if n == 0 {
            return Ok(());
        }
        let mut p_a = a.ptr();
        let mut p_b = b.ptr();
        let mut p_o = out.ptr();
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 4] = [
            (&mut p_a as *mut CuDevicePtr).cast(),
            (&mut p_b as *mut CuDevicePtr).cast(),
            (&mut p_o as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
        ];
        let g = blocks_1d(n_u64, 256)?;
        self.launch(
            self.kernels.k_sub_f64,
            (g, 1, 1),
            (256, 1, 1),
            &mut params,
            "k_sub_f64",
        )
    }

    pub fn add_c64(
        &mut self,
        a: &RawDeviceBuf,
        b: &RawDeviceBuf,
        out: &mut RawDeviceBuf,
        n: usize,
    ) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.check_buf(a, "add_c64.a")?;
        self.check_buf(b, "add_c64.b")?;
        self.check_buf(out, "add_c64.out")?;
        if n == 0 {
            return Ok(());
        }
        let mut p_a = a.ptr();
        let mut p_b = b.ptr();
        let mut p_o = out.ptr();
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 4] = [
            (&mut p_a as *mut CuDevicePtr).cast(),
            (&mut p_b as *mut CuDevicePtr).cast(),
            (&mut p_o as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
        ];
        let g = blocks_1d(n_u64, 256)?;
        self.launch(
            self.kernels.k_add_c64,
            (g, 1, 1),
            (256, 1, 1),
            &mut params,
            "k_add_c64",
        )
    }

    pub fn screen_density_r(
        &mut self,
        total: &RawDeviceBuf,
        threshold: f64,
        out: &mut RawDeviceBuf,
        n: usize,
    ) -> Result<u64, CudaError> {
        self.ensure_healthy()?;
        self.check_buf(total, "screen_density.total")?;
        self.check_buf(out, "screen_density.out")?;
        if n == 0 {
            return Ok(0);
        }
        let blocks = reduce_blocks(n as u64);
        let p_partials = Self::ensure_scratch_buf(
            &self.lease,
            &mut self.scratch.partials_u64,
            blocks as usize * 8,
            "scratch_partials_u64",
        )?;
        let p_out =
            Self::ensure_scratch_buf(&self.lease, &mut self.scratch.out_u64, 8, "scratch_out_u64")?;
        let mut p_t = total.ptr();
        let mut thr = threshold;
        let mut p_o = out.ptr();
        let mut n_u64 = n as u64;
        let mut pp = p_partials;
        let mut params1: [*mut c_void; 5] = [
            (&mut p_t as *mut CuDevicePtr).cast(),
            (&mut thr as *mut f64).cast(),
            (&mut p_o as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut pp as *mut CuDevicePtr).cast(),
        ];
        self.launch(
            self.kernels.k_screen_density_r_stage1,
            (blocks, 1, 1),
            (REDUCE_BLOCK, 1, 1),
            &mut params1,
            "k_screen_density_r_stage1",
        )?;
        let mut blk_v = blocks;
        let mut po = p_out;
        let mut params2: [*mut c_void; 3] = [
            (&mut pp as *mut CuDevicePtr).cast(),
            (&mut blk_v as *mut u32).cast(),
            (&mut po as *mut CuDevicePtr).cast(),
        ];
        self.launch(
            self.kernels.k_reduce_sum_u64_finalize,
            (1, 1, 1),
            (REDUCE_BLOCK, 1, 1),
            &mut params2,
            "k_reduce_sum_u64_finalize",
        )?;
        let mut count = 0u64;
        // SAFETY: `p_out` holds 8 bytes; synced immediately below.
        let code = unsafe {
            (self.lease.apis.cu_memcpy_dtoh_async)(
                (&mut count as *mut u64).cast::<c_void>(),
                p_out,
                8,
                self.lease.stream,
            )
        };
        if let Err(e) = self
            .lease
            .apis
            .check_cu(code, "cuMemcpyDtoHAsync(screened_count)")
        {
            return self.fail_and_poison(e);
        }
        self.synchronize()?;
        self.counters.d2h_calls += 1;
        self.counters.d2h_bytes += 8;
        Ok(count)
    }

    pub fn apply_grad_multipliers_batch3(
        &mut self,
        rho_g: &RawDeviceBuf,
        grad_mult: &RawDeviceBuf,
        grad_g: &mut RawDeviceBuf,
        n: usize,
    ) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.check_buf(rho_g, "grad_mult.rho_g")?;
        self.check_buf(grad_mult, "grad_mult.grad_mult")?;
        self.check_buf(grad_g, "grad_mult.grad_g")?;
        if n == 0 {
            return Ok(());
        }
        let mut p_r = rho_g.ptr();
        let mut p_m = grad_mult.ptr();
        let mut p_g = grad_g.ptr();
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 4] = [
            (&mut p_r as *mut CuDevicePtr).cast(),
            (&mut p_m as *mut CuDevicePtr).cast(),
            (&mut p_g as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
        ];
        let g = blocks_1d(n_u64, 256)?;
        self.launch(
            self.kernels.k_apply_grad_multipliers_batch3,
            (g, 1, 1),
            (256, 1, 1),
            &mut params,
            "k_apply_grad_multipliers_batch3",
        )
    }

    pub fn form_rho_sigma(
        &mut self,
        total: &RawDeviceBuf,
        grad_r: &RawDeviceBuf,
        n: usize,
        threshold: f64,
        rho_eff: &mut RawDeviceBuf,
        sigma: &mut RawDeviceBuf,
    ) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.check_buf(total, "form_rho_sigma.total")?;
        self.check_buf(grad_r, "form_rho_sigma.grad_r")?;
        self.check_buf(rho_eff, "form_rho_sigma.rho_eff")?;
        self.check_buf(sigma, "form_rho_sigma.sigma")?;
        if n == 0 {
            return Ok(());
        }
        let mut p_t = total.ptr();
        let mut p_g = grad_r.ptr();
        let mut n_u64 = n as u64;
        let mut thr = threshold;
        let mut p_r = rho_eff.ptr();
        let mut p_s = sigma.ptr();
        let mut params: [*mut c_void; 6] = [
            (&mut p_t as *mut CuDevicePtr).cast(),
            (&mut p_g as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut thr as *mut f64).cast(),
            (&mut p_r as *mut CuDevicePtr).cast(),
            (&mut p_s as *mut CuDevicePtr).cast(),
        ];
        let g = blocks_1d(n_u64, 256)?;
        self.launch(
            self.kernels.k_form_rho_sigma,
            (g, 1, 1),
            (256, 1, 1),
            &mut params,
            "k_form_rho_sigma",
        )
    }

    pub fn form_fluxes_batch3(
        &mut self,
        grad_r: &RawDeviceBuf,
        factor: &RawDeviceBuf,
        flux_c64: &mut RawDeviceBuf,
        n: usize,
    ) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.check_buf(grad_r, "form_fluxes.grad_r")?;
        self.check_buf(factor, "form_fluxes.factor")?;
        self.check_buf(flux_c64, "form_fluxes.flux_c64")?;
        if n == 0 {
            return Ok(());
        }
        let mut p_g = grad_r.ptr();
        let mut p_f = factor.ptr();
        let mut p_o = flux_c64.ptr();
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 4] = [
            (&mut p_g as *mut CuDevicePtr).cast(),
            (&mut p_f as *mut CuDevicePtr).cast(),
            (&mut p_o as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
        ];
        let g = blocks_1d(n_u64, 256)?;
        self.launch(
            self.kernels.k_form_fluxes_batch3,
            (g, 1, 1),
            (256, 1, 1),
            &mut params,
            "k_form_fluxes_batch3",
        )
    }

    pub fn accumulate_divergence_g(
        &mut self,
        flux_g: &RawDeviceBuf,
        grad_mult: &RawDeviceBuf,
        inv_n: f64,
        div_g: &mut RawDeviceBuf,
        n: usize,
    ) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.check_buf(flux_g, "accum_div.flux_g")?;
        self.check_buf(grad_mult, "accum_div.grad_mult")?;
        self.check_buf(div_g, "accum_div.div_g")?;
        if n == 0 {
            return Ok(());
        }
        let mut p_f = flux_g.ptr();
        let mut p_m = grad_mult.ptr();
        let mut inv_n_v = inv_n;
        let mut p_d = div_g.ptr();
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 5] = [
            (&mut p_f as *mut CuDevicePtr).cast(),
            (&mut p_m as *mut CuDevicePtr).cast(),
            (&mut inv_n_v as *mut f64).cast(),
            (&mut p_d as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
        ];
        let g = blocks_1d(n_u64, 256)?;
        self.launch(
            self.kernels.k_accumulate_divergence_g,
            (g, 1, 1),
            (256, 1, 1),
            &mut params,
            "k_accumulate_divergence_g",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn finalize_pbe_potentials(
        &mut self,
        vrho: &RawDeviceBuf,
        div_c64: &RawDeviceBuf,
        vh: &RawDeviceBuf,
        v_ion: &RawDeviceBuf,
        total: &RawDeviceBuf,
        threshold: f64,
        screening: bool,
        vxc_out: &mut RawDeviceBuf,
        hxc_out: &mut RawDeviceBuf,
        v_eff_out: &mut RawDeviceBuf,
        n: usize,
    ) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.check_buf(vrho, "finalize_pbe.vrho")?;
        self.check_buf(div_c64, "finalize_pbe.div_c64")?;
        self.check_buf(vh, "finalize_pbe.vh")?;
        self.check_buf(v_ion, "finalize_pbe.v_ion")?;
        self.check_buf(total, "finalize_pbe.total")?;
        self.check_buf(vxc_out, "finalize_pbe.vxc_out")?;
        self.check_buf(hxc_out, "finalize_pbe.hxc_out")?;
        self.check_buf(v_eff_out, "finalize_pbe.v_eff_out")?;
        if n == 0 {
            return Ok(());
        }
        let mut p_vrho = vrho.ptr();
        let mut p_div = div_c64.ptr();
        let mut p_vh = vh.ptr();
        let mut p_vion = v_ion.ptr();
        let mut p_tot = total.ptr();
        let mut thr = threshold;
        let mut scr: u32 = u32::from(screening);
        let mut p_vxc = vxc_out.ptr();
        let mut p_hxc = hxc_out.ptr();
        let mut p_veff = v_eff_out.ptr();
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 11] = [
            (&mut p_vrho as *mut CuDevicePtr).cast(),
            (&mut p_div as *mut CuDevicePtr).cast(),
            (&mut p_vh as *mut CuDevicePtr).cast(),
            (&mut p_vion as *mut CuDevicePtr).cast(),
            (&mut p_tot as *mut CuDevicePtr).cast(),
            (&mut thr as *mut f64).cast(),
            (&mut scr as *mut u32).cast(),
            (&mut p_vxc as *mut CuDevicePtr).cast(),
            (&mut p_hxc as *mut CuDevicePtr).cast(),
            (&mut p_veff as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
        ];
        let g = blocks_1d(n_u64, 256)?;
        self.launch(
            self.kernels.k_finalize_pbe_potentials,
            (g, 1, 1),
            (256, 1, 1),
            &mut params,
            "k_finalize_pbe_potentials",
        )
    }
}

impl Drop for RawSession {
    fn drop(&mut self) {
        // Strict ordered teardown:
        // 1. Activate context and synchronize ordered stream (even on unwind).
        // 2. Destroy all cached cuFFT plans and release workspace budget.
        // 3. Destroy stream-bound cuBLAS handle.
        // 4. Unload AOT kernel module.
        // 5. Drop internal scratch buffers (frees device memory before context drop).
        // 6. Destroy CUDA events.
        // 7. `self.lease` drops last (destroying stream + releasing primary ctx).
        // SAFETY: All handles belong to `self.lease.ctx` and are destroyed once.
        unsafe {
            let _ = (self.lease.apis.cu_ctx_set_current)(self.lease.ctx);
            let _ = (self.lease.apis.cu_stream_synchronize)(self.lease.stream);
        }
        for (_, plan) in self.fft_plans.drain() {
            // SAFETY: Plan was created in this context and stream is idle.
            unsafe {
                let _ = (self.lease.apis.cufft_destroy)(plan.handle);
            }
            if let Ok(mut b) = self.lease.budget.lock() {
                b.release_fft_workspace(plan.work_size);
            }
        }
        if !self.cublas.is_null() {
            // SAFETY: cuBLAS handle was created in this context and stream is idle.
            unsafe {
                let _ = (self.lease.apis.cublas_destroy)(self.cublas);
            }
            self.cublas = std::ptr::null_mut();
        }
        if !self.module.is_null() {
            // SAFETY: Module was loaded in this context and no kernels are active.
            unsafe {
                let _ = (self.lease.apis.cu_module_unload)(self.module);
            }
            self.module = std::ptr::null_mut();
        }
        self.scratch = InternalScratch::empty();
        // SAFETY: Events belong to this context and stream is idle.
        unsafe {
            if !self.evt_start.is_null() {
                let _ = (self.lease.apis.cu_event_destroy)(self.evt_start);
            }
            if !self.evt_end.is_null() {
                let _ = (self.lease.apis.cu_event_destroy)(self.evt_end);
            }
        }
    }
}
