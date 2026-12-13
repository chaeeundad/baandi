//! Private optional NVIDIA CUDA FP64 FFI adapter for `dft-numerics`.
//!
//! When the `cuda` feature is OFF:
//! - Zero external libraries are linked or loaded.
//! - `build.rs` performs zero work and never invokes `nvcc`.
//! - Only neutral error, provenance, counter, and budget types are compiled.
//!
//! When the `cuda` feature is ON:
//! - `libcuda.so.1`, `libcublas.so.13`, and `libcufft.so.12` are loaded lazily
//!   via `libloading` ONLY when `RawSession::new` is called.
//! - Ahead-of-time FP64 kernels compiled by `build.rs` are embedded with their
//!   SHA-256 manifest.

pub mod error;

#[cfg(feature = "cuda")]
mod ffi;
#[cfg(feature = "cuda")]
pub mod session;

pub use error::{
    BackendCounters, ComplexSolveMemorySpec, CudaError, DeviceProvenance, MemoryBudget,
};

#[cfg(feature = "cuda")]
pub use session::{BlasOp, RawDeviceBuf, RawSession};

/// True only when `dft-cuda` was compiled with the `cuda` feature.
pub const CUDA_FEATURE_ENABLED: bool = cfg!(feature = "cuda");
