//! Runtime dynamic MPI bridge resolved directly from the loaded `liblammps` dependency DAG
//! (ADR 0068).
//!
//! BAANDI does not link MPI at compile time. When an MPI-enabled `liblammps` shared library is
//! loaded via `libloading`, its linked Open MPI symbols (`MPI_Comm_rank`, `MPI_Allreduce`,
//! `MPI_Bcast`, `MPI_Allgather`, `MPI_Allgatherv`, etc.) are resolved from the same library
//! handle. Currently only Open MPI (qualified on 1/2/4 ranks) is supported; non-Open-MPI
//! libraries fail closed with an actionable diagnostic rather than running an unverified ABI.
#![allow(unsafe_code)]

use crate::LammpsError;
use std::ffi::{c_int, c_void};

const MPI_SUCCESS: c_int = 0;

type MpiInitializedFn = unsafe extern "C" fn(*mut c_int) -> c_int;
type MpiFinalizedFn = unsafe extern "C" fn(*mut c_int) -> c_int;
type MpiFinalizeFn = unsafe extern "C" fn() -> c_int;

// Open MPI ABI: MPI_Comm, MPI_Datatype, MPI_Op are opaque `*mut c_void` pointers.
type OmpiCommRankFn = unsafe extern "C" fn(*mut c_void, *mut c_int) -> c_int;
type OmpiCommSizeFn = unsafe extern "C" fn(*mut c_void, *mut c_int) -> c_int;
type OmpiBarrierFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type OmpiAllreduceFn = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    c_int,
    *mut c_void,
    *mut c_void,
    *mut c_void,
) -> c_int;
type OmpiBcastFn =
    unsafe extern "C" fn(*mut c_void, c_int, *mut c_void, c_int, *mut c_void) -> c_int;
type OmpiAllgatherFn = unsafe extern "C" fn(
    *const c_void,
    c_int,
    *mut c_void,
    *mut c_void,
    c_int,
    *mut c_void,
    *mut c_void,
) -> c_int;
type OmpiAllgathervFn = unsafe extern "C" fn(
    *const c_void,
    c_int,
    *mut c_void,
    *mut c_void,
    *const c_int,
    *const c_int,
    *mut c_void,
    *mut c_void,
) -> c_int;

#[derive(Clone, Copy)]
struct OmpiVtable {
    comm_world: *mut c_void,
    dt_double: *mut c_void,
    dt_int64: *mut c_void,
    op_sum: *mut c_void,
    op_min: *mut c_void,
    op_max: *mut c_void,
    comm_rank: OmpiCommRankFn,
    comm_size: OmpiCommSizeFn,
    barrier: OmpiBarrierFn,
    allreduce: OmpiAllreduceFn,
    bcast: OmpiBcastFn,
    allgather: OmpiAllgatherFn,
    allgatherv: OmpiAllgathervFn,
    initialized: MpiInitializedFn,
    finalized: MpiFinalizedFn,
    finalize: MpiFinalizeFn,
}

// SAFETY: Open MPI predefined global handles and C function pointers are process-global immutable
// addresses valid for the lifetime of the leaked shared library.
unsafe impl Send for OmpiVtable {}
// SAFETY: Open MPI predefined global handles and C function pointers are process-global immutable
// addresses valid for the lifetime of the leaked shared library.
unsafe impl Sync for OmpiVtable {}

pub(crate) struct MpiRuntime {
    ompi: OmpiVtable,
}

fn load_sym<T: Copy>(
    lib: &'static libloading::Library,
    name: &'static [u8],
    display: &str,
) -> Result<T, String> {
    // SAFETY: `lib` is leaked for `'static` and `T` matches the documented Open MPI C ABI signature.
    unsafe {
        lib.get::<T>(name)
            .map(|s| *s)
            .map_err(|e| format!("missing MPI symbol '{display}' ({e})"))
    }
}

fn load_data_addr(
    lib: &'static libloading::Library,
    name: &'static [u8],
    display: &str,
) -> Result<*mut c_void, String> {
    // SAFETY: `libloading::Library::get::<*mut c_void>` returns the raw `dlsym` symbol address
    // (`&ompi_mpi_comm_world`, etc.) in `*sym` without dereferencing the global object.
    unsafe {
        lib.get::<*mut c_void>(name)
            .map(|s| *s)
            .map_err(|e| format!("missing Open MPI handle symbol '{display}' ({e})"))
    }
}

impl MpiRuntime {
    /// Resolve Open MPI runtime symbols from the same `libloading::Library` handle as `liblammps`.
    /// Fails closed on non-Open-MPI libraries (MPICH/Intel MPI ABIs are not yet hardware-qualified).
    pub(crate) fn from_library(lib: &'static libloading::Library) -> Result<Self, String> {
        let comm_world = load_data_addr(lib, b"ompi_mpi_comm_world\0", "ompi_mpi_comm_world")
            .map_err(|_| {
                "loaded MPI-enabled liblammps does not export Open MPI symbols (ompi_mpi_comm_world); \
                 currently only Open MPI is qualified for multi-rank `baandi ces` \
                 (MPICH/Intel MPI ABIs are not yet verified on multi-rank hardware)"
                    .to_owned()
            })?;
        let ompi = OmpiVtable {
            comm_world,
            dt_double: load_data_addr(lib, b"ompi_mpi_double\0", "ompi_mpi_double")?,
            dt_int64: load_data_addr(lib, b"ompi_mpi_int64_t\0", "ompi_mpi_int64_t")?,
            op_sum: load_data_addr(lib, b"ompi_mpi_op_sum\0", "ompi_mpi_op_sum")?,
            op_min: load_data_addr(lib, b"ompi_mpi_op_min\0", "ompi_mpi_op_min")?,
            op_max: load_data_addr(lib, b"ompi_mpi_op_max\0", "ompi_mpi_op_max")?,
            comm_rank: load_sym(lib, b"MPI_Comm_rank\0", "MPI_Comm_rank")?,
            comm_size: load_sym(lib, b"MPI_Comm_size\0", "MPI_Comm_size")?,
            barrier: load_sym(lib, b"MPI_Barrier\0", "MPI_Barrier")?,
            allreduce: load_sym(lib, b"MPI_Allreduce\0", "MPI_Allreduce")?,
            bcast: load_sym(lib, b"MPI_Bcast\0", "MPI_Bcast")?,
            allgather: load_sym(lib, b"MPI_Allgather\0", "MPI_Allgather")?,
            allgatherv: load_sym(lib, b"MPI_Allgatherv\0", "MPI_Allgatherv")?,
            initialized: load_sym(lib, b"MPI_Initialized\0", "MPI_Initialized")?,
            finalized: load_sym(lib, b"MPI_Finalized\0", "MPI_Finalized")?,
            finalize: load_sym(lib, b"MPI_Finalize\0", "MPI_Finalize")?,
        };
        Ok(Self { ompi })
    }

    pub(crate) fn is_initialized(&self) -> bool {
        let mut flag: c_int = 0;
        // SAFETY: `MPI_Initialized` writes to a valid stack `c_int` pointer.
        let rc = unsafe { (self.ompi.initialized)(&mut flag) };
        rc == MPI_SUCCESS && flag != 0
    }

    pub(crate) fn is_finalized(&self) -> bool {
        let mut flag: c_int = 0;
        // SAFETY: `MPI_Finalized` writes to a valid stack `c_int` pointer.
        let rc = unsafe { (self.ompi.finalized)(&mut flag) };
        rc == MPI_SUCCESS && flag != 0
    }

    pub(crate) fn finalize_if_needed(&self) {
        if self.is_initialized() && !self.is_finalized() {
            // SAFETY: Caller invokes this once right before process exit after all sessions drop.
            unsafe {
                let _ = (self.ompi.finalize)();
            }
        }
    }

    pub(crate) fn rank_and_size(&self) -> Result<(i32, i32), LammpsError> {
        if !self.is_initialized() {
            return Err(LammpsError::Runtime(
                "MPI runtime is not initialized after opening MPI-enabled liblammps".into(),
            ));
        }
        let mut rank: c_int = -1;
        let mut size: c_int = 0;
        // SAFETY: MPI is initialized; `MPI_Comm_rank`/`MPI_Comm_size` write to valid stack `c_int`s.
        let (rc_r, rc_s) = unsafe {
            (
                (self.ompi.comm_rank)(self.ompi.comm_world, &mut rank),
                (self.ompi.comm_size)(self.ompi.comm_world, &mut size),
            )
        };
        if rc_r != MPI_SUCCESS || rc_s != MPI_SUCCESS || rank < 0 || size < 1 || rank >= size {
            return Err(LammpsError::Runtime(format!(
                "MPI_Comm_rank/MPI_Comm_size failed (rc_rank={rc_r}, rc_size={rc_s}, rank={rank}, size={size})"
            )));
        }
        Ok((rank, size))
    }
}

/// Safe MPI collective context for `baandi ces` (`size == 1` is a zero-overhead serial no-op).
#[derive(Clone, Copy)]
pub struct MpiContext {
    runtime: Option<&'static MpiRuntime>,
    rank: i32,
    size: i32,
}

impl MpiContext {
    /// Process-local identity, for comparison with the DFT adapter before collectives.
    pub fn world_identity(self) -> Option<usize> {
        self.runtime.map(|r| r.ompi.comm_world as usize)
    }

    /// Serial single-rank context (zero MPI calls).
    pub const fn serial() -> Self {
        Self {
            runtime: None,
            rank: 0,
            size: 1,
        }
    }

    pub(crate) fn from_runtime(runtime: &'static MpiRuntime) -> Result<Self, LammpsError> {
        let (rank, size) = runtime.rank_and_size()?;
        Ok(Self {
            runtime: Some(runtime),
            rank,
            size,
        })
    }

    pub const fn rank(self) -> i32 {
        self.rank
    }

    pub const fn size(self) -> i32 {
        self.size
    }

    pub const fn is_root(self) -> bool {
        self.rank == 0
    }

    pub const fn is_parallel(self) -> bool {
        self.size > 1
    }

    pub fn barrier(self) -> Result<(), LammpsError> {
        if self.size <= 1 {
            return Ok(());
        }
        let v = self.runtime.expect("parallel context has runtime").ompi;
        // SAFETY: MPI is initialized and all ranks enter `MPI_Barrier(MPI_COMM_WORLD)` collectively.
        let rc = unsafe { (v.barrier)(v.comm_world) };
        check_rc("MPI_Barrier", rc)
    }

    pub fn allreduce_sum_f64(self, val: f64) -> Result<f64, LammpsError> {
        if self.size <= 1 {
            return Ok(val);
        }
        let mut out = 0.0_f64;
        let v = self.runtime.expect("parallel context has runtime").ompi;
        // SAFETY: `val` and `out` are distinct live `f64` stack locations matching `MPI_DOUBLE`.
        let rc = unsafe {
            (v.allreduce)(
                (&val as *const f64).cast::<c_void>(),
                (&mut out as *mut f64).cast::<c_void>(),
                1,
                v.dt_double,
                v.op_sum,
                v.comm_world,
            )
        };
        check_rc("MPI_Allreduce(f64, SUM)", rc)?;
        Ok(out)
    }

    pub fn allreduce_sum_f64_in_place(self, buf: &mut [f64]) -> Result<(), LammpsError> {
        if self.size <= 1 || buf.is_empty() {
            return Ok(());
        }
        let count = c_int::try_from(buf.len())
            .map_err(|_| LammpsError::Runtime("MPI buffer length exceeds c_int::MAX".into()))?;
        let mut recv = vec![0.0_f64; buf.len()];
        let v = self.runtime.expect("parallel context has runtime").ompi;
        // SAFETY: `buf` and `recv` are non-overlapping slices of `count` `f64` elements.
        let rc = unsafe {
            (v.allreduce)(
                buf.as_ptr().cast::<c_void>(),
                recv.as_mut_ptr().cast::<c_void>(),
                count,
                v.dt_double,
                v.op_sum,
                v.comm_world,
            )
        };
        check_rc("MPI_Allreduce(f64[], SUM)", rc)?;
        buf.copy_from_slice(&recv);
        Ok(())
    }

    pub fn allreduce_sum_i64(self, val: i64) -> Result<i64, LammpsError> {
        self.allreduce_i64_op(val, IntOp::Sum)
    }

    pub fn allreduce_min_i64(self, val: i64) -> Result<i64, LammpsError> {
        self.allreduce_i64_op(val, IntOp::Min)
    }

    pub fn allreduce_max_i64(self, val: i64) -> Result<i64, LammpsError> {
        self.allreduce_i64_op(val, IntOp::Max)
    }

    fn allreduce_i64_op(self, val: i64, op: IntOp) -> Result<i64, LammpsError> {
        if self.size <= 1 {
            return Ok(val);
        }
        let mut out = 0_i64;
        let v = self.runtime.expect("parallel context has runtime").ompi;
        let op_h = match op {
            IntOp::Sum => v.op_sum,
            IntOp::Min => v.op_min,
            IntOp::Max => v.op_max,
        };
        // SAFETY: `val` and `out` are distinct live `i64` stack locations matching `MPI_INT64_T`.
        let rc = unsafe {
            (v.allreduce)(
                (&val as *const i64).cast::<c_void>(),
                (&mut out as *mut i64).cast::<c_void>(),
                1,
                v.dt_int64,
                op_h,
                v.comm_world,
            )
        };
        check_rc("MPI_Allreduce(i64)", rc)?;
        Ok(out)
    }

    pub fn bcast_f64(self, buf: &mut [f64], root: i32) -> Result<(), LammpsError> {
        if self.size <= 1 || buf.is_empty() {
            return Ok(());
        }
        let count = c_int::try_from(buf.len())
            .map_err(|_| LammpsError::Runtime("MPI bcast length exceeds c_int::MAX".into()))?;
        let v = self.runtime.expect("parallel context has runtime").ompi;
        // SAFETY: `buf` is a live writable slice of `count` `f64` elements across all ranks.
        let rc = unsafe {
            (v.bcast)(
                buf.as_mut_ptr().cast::<c_void>(),
                count,
                v.dt_double,
                root as c_int,
                v.comm_world,
            )
        };
        check_rc("MPI_Bcast(f64)", rc)
    }

    pub fn bcast_i64(self, buf: &mut [i64], root: i32) -> Result<(), LammpsError> {
        if self.size <= 1 || buf.is_empty() {
            return Ok(());
        }
        let count = c_int::try_from(buf.len())
            .map_err(|_| LammpsError::Runtime("MPI bcast length exceeds c_int::MAX".into()))?;
        let v = self.runtime.expect("parallel context has runtime").ompi;
        // SAFETY: `buf` is a live writable slice of `count` `i64` elements across all ranks.
        let rc = unsafe {
            (v.bcast)(
                buf.as_mut_ptr().cast::<c_void>(),
                count,
                v.dt_int64,
                root as c_int,
                v.comm_world,
            )
        };
        check_rc("MPI_Bcast(i64)", rc)
    }

    /// Gather variable-length `i64` slices from all ranks into every rank's concatenated vector.
    pub fn allgatherv_i64(self, local: &[i64]) -> Result<Vec<i64>, LammpsError> {
        if self.size <= 1 {
            return Ok(local.to_vec());
        }
        let local_n = i64::try_from(local.len())
            .map_err(|_| LammpsError::Runtime("MPI local count overflow".into()))?;
        let (counts, displs, total) = self.gather_counts_and_displs(local_n)?;
        if total == 0 {
            return Ok(Vec::new());
        }
        let mut recv = vec![0_i64; total];
        let v = self.runtime.expect("parallel context has runtime").ompi;
        let send_n = counts[self.rank as usize];
        // SAFETY: `local` has `send_n` elements; `recv` has `total == sum(counts)` elements and
        // `counts`/`displs` have `self.size` entries computed from `MPI_Allgather`.
        let rc = unsafe {
            (v.allgatherv)(
                local.as_ptr().cast::<c_void>(),
                send_n,
                v.dt_int64,
                recv.as_mut_ptr().cast::<c_void>(),
                counts.as_ptr(),
                displs.as_ptr(),
                v.dt_int64,
                v.comm_world,
            )
        };
        check_rc("MPI_Allgatherv(i64)", rc)?;
        Ok(recv)
    }

    /// Gather variable-length `f64` slices from all ranks into every rank's concatenated vector.
    pub fn allgatherv_f64(self, local: &[f64]) -> Result<Vec<f64>, LammpsError> {
        if self.size <= 1 {
            return Ok(local.to_vec());
        }
        let local_n = i64::try_from(local.len())
            .map_err(|_| LammpsError::Runtime("MPI local count overflow".into()))?;
        let (counts, displs, total) = self.gather_counts_and_displs(local_n)?;
        if total == 0 {
            return Ok(Vec::new());
        }
        let mut recv = vec![0.0_f64; total];
        let v = self.runtime.expect("parallel context has runtime").ompi;
        let send_n = counts[self.rank as usize];
        // SAFETY: `local` has `send_n` elements; `recv` has `total == sum(counts)` elements and
        // `counts`/`displs` have `self.size` entries computed from `MPI_Allgather`.
        let rc = unsafe {
            (v.allgatherv)(
                local.as_ptr().cast::<c_void>(),
                send_n,
                v.dt_double,
                recv.as_mut_ptr().cast::<c_void>(),
                counts.as_ptr(),
                displs.as_ptr(),
                v.dt_double,
                v.comm_world,
            )
        };
        check_rc("MPI_Allgatherv(f64)", rc)?;
        Ok(recv)
    }

    fn gather_counts_and_displs(
        self,
        local_n: i64,
    ) -> Result<(Vec<c_int>, Vec<c_int>, usize), LammpsError> {
        let nprocs = self.size as usize;
        let mut raw_counts = vec![0_i64; nprocs];
        let v = self.runtime.expect("parallel context has runtime").ompi;
        // SAFETY: `local_n` is 1 `i64` and `raw_counts` has length `nprocs` (`MPI_Comm_size`).
        let rc = unsafe {
            (v.allgather)(
                (&local_n as *const i64).cast::<c_void>(),
                1,
                v.dt_int64,
                raw_counts.as_mut_ptr().cast::<c_void>(),
                1,
                v.dt_int64,
                v.comm_world,
            )
        };
        check_rc("MPI_Allgather(counts)", rc)?;

        let mut counts = Vec::with_capacity(nprocs);
        let mut displs = Vec::with_capacity(nprocs);
        let mut total: usize = 0;
        for &c in &raw_counts {
            let ci = c_int::try_from(c)
                .map_err(|_| LammpsError::Runtime(format!("invalid MPI count {c}")))?;
            let di = c_int::try_from(total)
                .map_err(|_| LammpsError::Runtime(format!("MPI displacement overflow {total}")))?;
            counts.push(ci);
            displs.push(di);
            total = total
                .checked_add(c as usize)
                .ok_or_else(|| LammpsError::Runtime("MPI total gather size overflow".into()))?;
        }
        Ok((counts, displs, total))
    }
}

#[derive(Clone, Copy)]
enum IntOp {
    Sum,
    Min,
    Max,
}

fn check_rc(op: &str, rc: c_int) -> Result<(), LammpsError> {
    if rc == MPI_SUCCESS {
        Ok(())
    } else {
        Err(LammpsError::Runtime(format!(
            "{op} failed with MPI error code {rc}"
        )))
    }
}

/// Detect whether the current process was launched under an MPI launcher (`mpirun` / `mpiexec` /
/// `srun`) with world size `> 1`, used to fail closed if a serial `liblammps` is loaded under
/// multi-rank MPI.
pub fn detect_mpi_launcher_world_size() -> Option<usize> {
    for var in [
        "OMPI_COMM_WORLD_SIZE",
        "PMI_SIZE",
        "PMIX_SIZE",
        "MV2_COMM_WORLD_SIZE",
    ] {
        if let Ok(raw) = std::env::var(var)
            && let Ok(n) = raw.trim().parse::<usize>()
            && n > 0
        {
            return Some(n);
        }
    }
    None
}
