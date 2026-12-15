//! Zero-link runtime FFI loaders for CUDA Driver API (`libcuda.so.1`),
//! cuBLAS (`libcublas.so.13`), and cuFFT (`libcufft.so.12`) via `libloading`.
//!
//! Libraries are NEVER linked at compile/load time and are opened lazily ONLY
//! when a CUDA session is explicitly constructed. A binary compiled with
//! `--features cuda` therefore runs CPU calculations on a driverless host with
//! zero NVIDIA shared libraries installed.
//!
//! Preconditions documented per unsafe block:
//! - Function pointer types match the NVIDIA CUDA 13.0 Driver API (`cuda.h`),
//!   cuBLAS (`cublas_api.h`), and cuFFT (`cufft.h`) C ABIs.
//! - Each `libloading::Library` handle is leaked into a process-lifetime
//!   `OnceLock` so resolved function pointers never dangle.
//! - Complex device scalars/buffers follow CUDA `vector_types.h` / `cuComplex.h`
//!   (`struct __builtin_align__(16) double2` / `cuDoubleComplex`, size 16 bytes,
//!   alignment 16 bytes — required by `libcublasLt.so.13` `movdqa` loads of
//!   `alpha`/`beta`), explicitly asserted at compile time.

use crate::error::CudaError;
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;

/// Opaque CUDA Driver API handles and scalar types.
pub(crate) type CuResult = c_int;
pub(crate) type CuDevice = c_int;
pub(crate) type CuDevicePtr = u64;
pub(crate) type CuContext = *mut c_void;
pub(crate) type CuStream = *mut c_void;
pub(crate) type CuEvent = *mut c_void;
pub(crate) type CuModule = *mut c_void;
pub(crate) type CuFunction = *mut c_void;

pub(crate) const CUDA_SUCCESS: CuResult = 0;
pub(crate) const CUDA_ERROR_NOT_READY: CuResult = 600;
pub(crate) const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub(crate) const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub(crate) const CU_STREAM_NON_BLOCKING: c_uint = 1;
pub(crate) const CU_EVENT_DEFAULT: c_uint = 0;

/// Opaque cuBLAS handle and constants.
pub(crate) type CublasHandleRaw = *mut c_void;
pub(crate) type CublasStatus = c_int;
pub(crate) const CUBLAS_STATUS_SUCCESS: CublasStatus = 0;
pub(crate) const CUBLAS_OP_N: c_int = 0;
pub(crate) const CUBLAS_OP_T: c_int = 1;
pub(crate) const CUBLAS_OP_C: c_int = 2;
pub(crate) const CUBLAS_PEDANTIC_MATH: c_int = 2;

/// Opaque cuFFT handle and constants.
pub(crate) type CufftHandleRaw = c_int;
pub(crate) type CufftResult = c_int;
pub(crate) const CUFFT_SUCCESS: CufftResult = 0;
pub(crate) const CUFFT_Z2Z: c_int = 0x69;
pub(crate) const CUFFT_FORWARD: c_int = -1;
pub(crate) const CUFFT_INVERSE: c_int = 1;

/// Audited interleaved FP64 complex ABI type (`cuDoubleComplex` / `double2`).
/// Matches CUDA `vector_types.h` (`struct __builtin_align__(16) double2`):
/// 16-byte alignment is required by `libcublasLt.so.13` (`movdqa` loads of
/// `&alpha`/`&beta` in `cublasZgemm_v2`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CuDoubleComplex {
    pub x: f64,
    pub y: f64,
}

const _: () = {
    assert!(std::mem::size_of::<CuDoubleComplex>() == 16);
    assert!(std::mem::align_of::<CuDoubleComplex>() == 16);
    assert!(std::mem::size_of::<num_complex::Complex64>() == 16);
    assert!(std::mem::align_of::<num_complex::Complex64>() == 8);
};

// Function pointer typedefs matching CUDA 13.0 headers.
type FnCuInit = unsafe extern "C" fn(c_uint) -> CuResult;
type FnCuDriverGetVersion = unsafe extern "C" fn(*mut c_int) -> CuResult;
type FnCuDeviceGetCount = unsafe extern "C" fn(*mut c_int) -> CuResult;
type FnCuDeviceGet = unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult;
type FnCuDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult;
type FnCuDeviceGetUuid = unsafe extern "C" fn(*mut [u8; 16], CuDevice) -> CuResult;
type FnCuDeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult;
type FnCuDeviceTotalMem = unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult;
type FnCuDevicePrimaryCtxRetain = unsafe extern "C" fn(*mut CuContext, CuDevice) -> CuResult;
type FnCuDevicePrimaryCtxRelease = unsafe extern "C" fn(CuDevice) -> CuResult;
type FnCuCtxSetCurrent = unsafe extern "C" fn(CuContext) -> CuResult;
type FnCuMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult;
type FnCuMemAlloc = unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult;
type FnCuMemFree = unsafe extern "C" fn(CuDevicePtr) -> CuResult;
type FnCuMemcpyHtoDAsync =
    unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult;
type FnCuMemcpyDtoHAsync =
    unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult;
type FnCuMemcpyDtoDAsync =
    unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize, CuStream) -> CuResult;
type FnCuMemsetD8Async = unsafe extern "C" fn(CuDevicePtr, u8, usize, CuStream) -> CuResult;
type FnCuStreamCreate = unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult;
type FnCuStreamDestroy = unsafe extern "C" fn(CuStream) -> CuResult;
type FnCuStreamSynchronize = unsafe extern "C" fn(CuStream) -> CuResult;
type FnCuStreamQuery = unsafe extern "C" fn(CuStream) -> CuResult;
type FnCuEventCreate = unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult;
type FnCuEventDestroy = unsafe extern "C" fn(CuEvent) -> CuResult;
type FnCuEventRecord = unsafe extern "C" fn(CuEvent, CuStream) -> CuResult;
type FnCuEventSynchronize = unsafe extern "C" fn(CuEvent) -> CuResult;
type FnCuEventElapsedTime = unsafe extern "C" fn(*mut f32, CuEvent, CuEvent) -> CuResult;
type FnCuModuleLoadData = unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult;
type FnCuModuleUnload = unsafe extern "C" fn(CuModule) -> CuResult;
type FnCuModuleGetFunction =
    unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
type FnCuLaunchKernel = unsafe extern "C" fn(
    CuFunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CuStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CuResult;
type FnCuGetErrorName = unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult;
type FnCuGetErrorString = unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult;

type FnCublasCreate = unsafe extern "C" fn(*mut CublasHandleRaw) -> CublasStatus;
type FnCublasDestroy = unsafe extern "C" fn(CublasHandleRaw) -> CublasStatus;
type FnCublasGetVersion = unsafe extern "C" fn(CublasHandleRaw, *mut c_int) -> CublasStatus;
type FnCublasSetStream = unsafe extern "C" fn(CublasHandleRaw, CuStream) -> CublasStatus;
type FnCublasSetMathMode = unsafe extern "C" fn(CublasHandleRaw, c_int) -> CublasStatus;
type FnCublasZgemm = unsafe extern "C" fn(
    CublasHandleRaw,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const CuDoubleComplex,
    *const CuDoubleComplex,
    c_int,
    *const CuDoubleComplex,
    c_int,
    *const CuDoubleComplex,
    *mut CuDoubleComplex,
    c_int,
) -> CublasStatus;

type FnCufftGetVersion = unsafe extern "C" fn(*mut c_int) -> CufftResult;
type FnCufftCreate = unsafe extern "C" fn(*mut CufftHandleRaw) -> CufftResult;
type FnCufftSetStream = unsafe extern "C" fn(CufftHandleRaw, CuStream) -> CufftResult;
type FnCufftMakePlanMany = unsafe extern "C" fn(
    CufftHandleRaw,
    c_int,
    *mut c_int,
    *mut c_int,
    c_int,
    c_int,
    *mut c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *mut usize,
) -> CufftResult;
type FnCufftExecZ2Z = unsafe extern "C" fn(
    CufftHandleRaw,
    *mut CuDoubleComplex,
    *mut CuDoubleComplex,
    c_int,
) -> CufftResult;
type FnCufftDestroy = unsafe extern "C" fn(CufftHandleRaw) -> CufftResult;

pub(crate) struct CudaApis {
    pub loaded_libraries: Vec<String>,
    // Driver API
    pub cu_init: FnCuInit,
    pub cu_driver_get_version: FnCuDriverGetVersion,
    pub cu_device_get_count: FnCuDeviceGetCount,
    pub cu_device_get: FnCuDeviceGet,
    pub cu_device_get_name: FnCuDeviceGetName,
    pub cu_device_get_uuid: FnCuDeviceGetUuid,
    pub cu_device_get_attribute: FnCuDeviceGetAttribute,
    pub cu_device_total_mem: FnCuDeviceTotalMem,
    pub cu_device_primary_ctx_retain: FnCuDevicePrimaryCtxRetain,
    pub cu_device_primary_ctx_release: FnCuDevicePrimaryCtxRelease,
    pub cu_ctx_set_current: FnCuCtxSetCurrent,
    pub cu_mem_get_info: FnCuMemGetInfo,
    pub cu_mem_alloc: FnCuMemAlloc,
    pub cu_mem_free: FnCuMemFree,
    pub cu_memcpy_htod_async: FnCuMemcpyHtoDAsync,
    pub cu_memcpy_dtoh_async: FnCuMemcpyDtoHAsync,
    pub cu_memcpy_dtod_async: FnCuMemcpyDtoDAsync,
    pub cu_memset_d8_async: FnCuMemsetD8Async,
    pub cu_stream_create: FnCuStreamCreate,
    pub cu_stream_destroy: FnCuStreamDestroy,
    pub cu_stream_synchronize: FnCuStreamSynchronize,
    pub cu_stream_query: FnCuStreamQuery,
    pub cu_event_create: FnCuEventCreate,
    pub cu_event_destroy: FnCuEventDestroy,
    pub cu_event_record: FnCuEventRecord,
    pub cu_event_synchronize: FnCuEventSynchronize,
    pub cu_event_elapsed_time: FnCuEventElapsedTime,
    pub cu_module_load_data: FnCuModuleLoadData,
    pub cu_module_unload: FnCuModuleUnload,
    pub cu_module_get_function: FnCuModuleGetFunction,
    pub cu_launch_kernel: FnCuLaunchKernel,
    pub cu_get_error_name: FnCuGetErrorName,
    pub cu_get_error_string: FnCuGetErrorString,
    // cuBLAS 13
    pub cublas_create: FnCublasCreate,
    pub cublas_destroy: FnCublasDestroy,
    pub cublas_get_version: FnCublasGetVersion,
    pub cublas_set_stream: FnCublasSetStream,
    pub cublas_set_math_mode: FnCublasSetMathMode,
    pub cublas_zgemm: FnCublasZgemm,
    // cuFFT 12
    pub cufft_get_version: FnCufftGetVersion,
    pub cufft_create: FnCufftCreate,
    pub cufft_set_stream: FnCufftSetStream,
    pub cufft_make_plan_many: FnCufftMakePlanMany,
    pub cufft_exec_z2z: FnCufftExecZ2Z,
    pub cufft_destroy: FnCufftDestroy,
}

// SAFETY: `CudaApis` holds only immutable resolved function pointers from
// process-lifetime leaked shared libraries and owned metadata strings.
unsafe impl Send for CudaApis {}
// SAFETY: All function pointers are immutable once resolved.
unsafe impl Sync for CudaApis {}

static LOADED: OnceLock<Result<&'static CudaApis, CudaError>> = OnceLock::new();

fn open_first(
    label: &str,
    candidates: &[&str],
) -> Result<(&'static libloading::Library, String), CudaError> {
    let mut errors = Vec::new();
    for &path in candidates {
        // SAFETY: Opening a versioned NVIDIA shared library from trusted system
        // or toolkit paths runs its standard dynamic-loader initializers. The
        // returned Library is leaked below so resolved symbols never dangle.
        match unsafe { libloading::Library::new(path) } {
            Ok(lib) => {
                let leaked: &'static libloading::Library = Box::leak(Box::new(lib));
                return Ok((leaked, path.to_string()));
            }
            Err(e) => errors.push(format!("{path}: {e}")),
        }
    }
    Err(CudaError::LibraryFailure {
        library: label.to_string(),
        detail: format!("failed to load versioned library ({})", errors.join("; ")),
    })
}

fn sym<T: Copy>(
    lib: &'static libloading::Library,
    lib_name: &str,
    name: &str,
) -> Result<T, CudaError> {
    let mut bytes = Vec::with_capacity(name.len() + 1);
    bytes.extend_from_slice(name.as_bytes());
    bytes.push(0);
    // SAFETY: `T` is a C function pointer type matching the documented CUDA
    // 13.0 header signature for `name`, and `lib` is leaked for process lifetime.
    unsafe {
        lib.get::<T>(&bytes)
            .map(|s| *s)
            .map_err(|e| CudaError::LibraryFailure {
                library: lib_name.to_string(),
                detail: format!("missing symbol `{name}`: {e}"),
            })
    }
}

impl CudaApis {
    /// Lazily load versioned `libcuda.so.1`, `libcublas.so.13`, and
    /// `libcufft.so.12` on first CUDA session request.
    pub(crate) fn load() -> Result<&'static CudaApis, CudaError> {
        let res = LOADED.get_or_init(|| {
            // Trusted versioned shared-library roots only (no unversioned guesses).
            let (libcuda, libcuda_name) = open_first(
                "libcuda.so.1",
                &[
                    "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
                    "/usr/lib64/libcuda.so.1",
                    "libcuda.so.1",
                ],
            )?;
            let (libcublas, libcublas_name) = open_first(
                "libcublas.so.13",
                &[
                    "/usr/local/cuda/lib64/libcublas.so.13",
                    "/usr/local/cuda-13.0/lib64/libcublas.so.13",
                    "libcublas.so.13",
                ],
            )?;
            let (libcufft, libcufft_name) = open_first(
                "libcufft.so.12",
                &[
                    "/usr/local/cuda/lib64/libcufft.so.12",
                    "/usr/local/cuda-13.0/lib64/libcufft.so.12",
                    "libcufft.so.12",
                ],
            )?;

            let cu_device_get_uuid = sym(libcuda, "libcuda.so.1", "cuDeviceGetUuid_v2")
                .or_else(|_| sym(libcuda, "libcuda.so.1", "cuDeviceGetUuid"))?;

            let apis = CudaApis {
                loaded_libraries: vec![libcuda_name, libcublas_name, libcufft_name],
                cu_init: sym(libcuda, "libcuda.so.1", "cuInit")?,
                cu_driver_get_version: sym(libcuda, "libcuda.so.1", "cuDriverGetVersion")?,
                cu_device_get_count: sym(libcuda, "libcuda.so.1", "cuDeviceGetCount")?,
                cu_device_get: sym(libcuda, "libcuda.so.1", "cuDeviceGet")?,
                cu_device_get_name: sym(libcuda, "libcuda.so.1", "cuDeviceGetName")?,
                cu_device_get_uuid,
                cu_device_get_attribute: sym(libcuda, "libcuda.so.1", "cuDeviceGetAttribute")?,
                cu_device_total_mem: sym(libcuda, "libcuda.so.1", "cuDeviceTotalMem_v2")?,
                cu_device_primary_ctx_retain: sym(
                    libcuda,
                    "libcuda.so.1",
                    "cuDevicePrimaryCtxRetain",
                )?,
                cu_device_primary_ctx_release: sym(
                    libcuda,
                    "libcuda.so.1",
                    "cuDevicePrimaryCtxRelease_v2",
                )?,
                cu_ctx_set_current: sym(libcuda, "libcuda.so.1", "cuCtxSetCurrent")?,
                cu_mem_get_info: sym(libcuda, "libcuda.so.1", "cuMemGetInfo_v2")?,
                cu_mem_alloc: sym(libcuda, "libcuda.so.1", "cuMemAlloc_v2")?,
                cu_mem_free: sym(libcuda, "libcuda.so.1", "cuMemFree_v2")?,
                cu_memcpy_htod_async: sym(libcuda, "libcuda.so.1", "cuMemcpyHtoDAsync_v2")?,
                cu_memcpy_dtoh_async: sym(libcuda, "libcuda.so.1", "cuMemcpyDtoHAsync_v2")?,
                cu_memcpy_dtod_async: sym(libcuda, "libcuda.so.1", "cuMemcpyDtoDAsync_v2")?,
                cu_memset_d8_async: sym(libcuda, "libcuda.so.1", "cuMemsetD8Async")?,
                cu_stream_create: sym(libcuda, "libcuda.so.1", "cuStreamCreate")?,
                cu_stream_destroy: sym(libcuda, "libcuda.so.1", "cuStreamDestroy_v2")?,
                cu_stream_synchronize: sym(libcuda, "libcuda.so.1", "cuStreamSynchronize")?,
                cu_stream_query: sym(libcuda, "libcuda.so.1", "cuStreamQuery")?,
                cu_event_create: sym(libcuda, "libcuda.so.1", "cuEventCreate")?,
                cu_event_destroy: sym(libcuda, "libcuda.so.1", "cuEventDestroy_v2")?,
                cu_event_record: sym(libcuda, "libcuda.so.1", "cuEventRecord")?,
                cu_event_synchronize: sym(libcuda, "libcuda.so.1", "cuEventSynchronize")?,
                cu_event_elapsed_time: sym(libcuda, "libcuda.so.1", "cuEventElapsedTime")?,
                cu_module_load_data: sym(libcuda, "libcuda.so.1", "cuModuleLoadData")?,
                cu_module_unload: sym(libcuda, "libcuda.so.1", "cuModuleUnload")?,
                cu_module_get_function: sym(libcuda, "libcuda.so.1", "cuModuleGetFunction")?,
                cu_launch_kernel: sym(libcuda, "libcuda.so.1", "cuLaunchKernel")?,
                cu_get_error_name: sym(libcuda, "libcuda.so.1", "cuGetErrorName")?,
                cu_get_error_string: sym(libcuda, "libcuda.so.1", "cuGetErrorString")?,
                cublas_create: sym(libcublas, "libcublas.so.13", "cublasCreate_v2")?,
                cublas_destroy: sym(libcublas, "libcublas.so.13", "cublasDestroy_v2")?,
                cublas_get_version: sym(libcublas, "libcublas.so.13", "cublasGetVersion_v2")?,
                cublas_set_stream: sym(libcublas, "libcublas.so.13", "cublasSetStream_v2")?,
                cublas_set_math_mode: sym(libcublas, "libcublas.so.13", "cublasSetMathMode")?,
                cublas_zgemm: sym(libcublas, "libcublas.so.13", "cublasZgemm_v2")?,
                cufft_get_version: sym(libcufft, "libcufft.so.12", "cufftGetVersion")?,
                cufft_create: sym(libcufft, "libcufft.so.12", "cufftCreate")?,
                cufft_set_stream: sym(libcufft, "libcufft.so.12", "cufftSetStream")?,
                cufft_make_plan_many: sym(libcufft, "libcufft.so.12", "cufftMakePlanMany")?,
                cufft_exec_z2z: sym(libcufft, "libcufft.so.12", "cufftExecZ2Z")?,
                cufft_destroy: sym(libcufft, "libcufft.so.12", "cufftDestroy")?,
            };
            Ok(Box::leak(Box::new(apis)))
        });
        match res {
            Ok(apis) => Ok(*apis),
            Err(e) => Err(e.clone()),
        }
    }

    /// Format a CUDA Driver error code into a typed `CudaError`.
    pub(crate) fn check_cu(&self, code: CuResult, op: &str) -> Result<(), CudaError> {
        if code == CUDA_SUCCESS {
            return Ok(());
        }
        let mut name_ptr: *const c_char = std::ptr::null();
        let mut msg_ptr: *const c_char = std::ptr::null();
        // SAFETY: `cuGetErrorName` and `cuGetErrorString` return static
        // NUL-terminated string pointers owned by the CUDA driver.
        unsafe {
            let _ = (self.cu_get_error_name)(code, &mut name_ptr);
            let _ = (self.cu_get_error_string)(code, &mut msg_ptr);
        }
        let name = if !name_ptr.is_null() {
            // SAFETY: Non-null pointer returned by `cuGetErrorName` is a static C string.
            unsafe { CStr::from_ptr(name_ptr) }
                .to_string_lossy()
                .into_owned()
        } else {
            format!("CUresult({code})")
        };
        let msg = if !msg_ptr.is_null() {
            // SAFETY: Non-null pointer returned by `cuGetErrorString` is a static C string.
            unsafe { CStr::from_ptr(msg_ptr) }
                .to_string_lossy()
                .into_owned()
        } else {
            String::new()
        };
        let detail = if msg.is_empty() {
            format!("{op} failed: {name} (code {code})")
        } else {
            format!("{op} failed: {name} ({msg}, code {code})")
        };
        // Classify OOM and sticky/device-lost errors distinctly.
        match code {
            2 => Err(CudaError::OutOfMemory {
                requested_bytes: 0,
                budget_bytes: 0,
                current_bytes: 0,
                device_free_bytes: None,
                reason: detail,
            }),
            // CUDA_ERROR_ILLEGAL_ADDRESS(700), LAUNCH_FAILED(719), ECC(214),
            // CONTEXT_IS_DESTROYED(709), HARDWARE_STACK(714), ILLEGAL_INSTRUCTION(715)
            214 | 700 | 709 | 714 | 715 | 716 | 718 | 719 | 999 => {
                Err(CudaError::DeviceLost(detail))
            }
            _ => Err(CudaError::LibraryFailure {
                library: "libcuda.so.1".to_string(),
                detail,
            }),
        }
    }

    pub(crate) fn check_cublas(&self, code: CublasStatus, op: &str) -> Result<(), CudaError> {
        if code == CUBLAS_STATUS_SUCCESS {
            return Ok(());
        }
        let name = match code {
            1 => "CUBLAS_STATUS_NOT_INITIALIZED",
            3 => "CUBLAS_STATUS_ALLOC_FAILED",
            7 => "CUBLAS_STATUS_INVALID_VALUE",
            8 => "CUBLAS_STATUS_ARCH_MISMATCH",
            11 => "CUBLAS_STATUS_MAPPING_ERROR",
            13 => "CUBLAS_STATUS_EXECUTION_FAILED",
            14 => "CUBLAS_STATUS_INTERNAL_ERROR",
            15 => "CUBLAS_STATUS_NOT_SUPPORTED",
            _ => "CUBLAS_STATUS_UNKNOWN",
        };
        Err(CudaError::LibraryFailure {
            library: "libcublas.so.13".to_string(),
            detail: format!("{op} failed: {name} (code {code})"),
        })
    }

    pub(crate) fn check_cufft(&self, code: CufftResult, op: &str) -> Result<(), CudaError> {
        if code == CUFFT_SUCCESS {
            return Ok(());
        }
        let name = match code {
            1 => "CUFFT_INVALID_PLAN",
            2 => "CUFFT_ALLOC_FAILED",
            3 => "CUFFT_INVALID_TYPE",
            4 => "CUFFT_INVALID_VALUE",
            5 => "CUFFT_INTERNAL_ERROR",
            6 => "CUFFT_EXEC_FAILED",
            7 => "CUFFT_SETUP_FAILED",
            8 => "CUFFT_INVALID_SIZE",
            9 => "CUFFT_UNALIGNED_DATA",
            11 => "CUFFT_INVALID_DEVICE",
            13 => "CUFFT_NO_WORKSPACE",
            14 => "CUFFT_NOT_IMPLEMENTED",
            16 => "CUFFT_NOT_SUPPORTED",
            _ => "CUFFT_UNKNOWN_ERROR",
        };
        Err(CudaError::LibraryFailure {
            library: "libcufft.so.12".to_string(),
            detail: format!("{op} failed: {name} (code {code})"),
        })
    }
}
