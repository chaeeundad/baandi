//! Open MPI ABI adapter. Handles are pointers; predefined communicator,
//! datatype and operation objects are the `ompi_mpi_*` data symbols.
use crate::MpiError;
use std::ffi::{c_char, c_int, c_void};

type Handle = *mut c_void;

#[repr(C)]
struct Opaque {
    _private: [u8; 0],
}

unsafe extern "C" {
    static ompi_mpi_comm_world: Opaque;
    static ompi_mpi_double: Opaque;
    static ompi_mpi_op_sum: Opaque;
    fn MPI_Init(argc: *mut c_int, argv: *mut *mut *mut c_char) -> c_int;
    fn MPI_Initialized(flag: *mut c_int) -> c_int;
    fn MPI_Finalized(flag: *mut c_int) -> c_int;
    fn MPI_Finalize() -> c_int;
    fn MPI_Comm_rank(comm: Handle, rank: *mut c_int) -> c_int;
    fn MPI_Comm_size(comm: Handle, size: *mut c_int) -> c_int;
    fn MPI_Barrier(comm: Handle) -> c_int;
    fn MPI_Comm_split(comm: Handle, color: c_int, key: c_int, newcomm: *mut Handle) -> c_int;
    fn MPI_Comm_free(comm: *mut Handle) -> c_int;
    fn MPI_Wtime() -> f64;
    fn MPI_Bcast(
        buffer: *mut c_void,
        count: c_int,
        datatype: Handle,
        root: c_int,
        comm: Handle,
    ) -> c_int;
    fn MPI_Allgatherv(
        sendbuf: *const c_void,
        sendcount: c_int,
        sendtype: Handle,
        recvbuf: *mut c_void,
        recvcounts: *const c_int,
        displs: *const c_int,
        recvtype: Handle,
        comm: Handle,
    ) -> c_int;
    fn MPI_Send(
        buf: *const c_void,
        count: c_int,
        datatype: Handle,
        dest: c_int,
        tag: c_int,
        comm: Handle,
    ) -> c_int;
    fn MPI_Recv(
        buf: *mut c_void,
        count: c_int,
        datatype: Handle,
        source: c_int,
        tag: c_int,
        comm: Handle,
        status: *mut c_void,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn MPI_Sendrecv(
        sendbuf: *const c_void,
        sendcount: c_int,
        sendtype: Handle,
        dest: c_int,
        sendtag: c_int,
        recvbuf: *mut c_void,
        recvcount: c_int,
        recvtype: Handle,
        source: c_int,
        recvtag: c_int,
        comm: Handle,
        status: *mut c_void,
    ) -> c_int;
    fn MPI_Alltoall(
        sendbuf: *const c_void,
        sendcount: c_int,
        sendtype: Handle,
        recvbuf: *mut c_void,
        recvcount: c_int,
        recvtype: Handle,
        comm: Handle,
    ) -> c_int;
}

fn check(name: &'static str, code: c_int) -> Result<(), MpiError> {
    if code == 0 {
        Ok(())
    } else {
        Err(MpiError::Call(name, code))
    }
}
fn count(n: usize, what: &'static str) -> Result<c_int, MpiError> {
    c_int::try_from(n).map_err(|_| MpiError::Shape(what))
}

thread_local! {
    // Persistent receive scratch of `tree_sum_f64` and the count/displacement
    // arrays of `allgatherv_f64` (F06): grow-only, reused by every call of the
    // calling thread (MPI is driven from the thread that initialised it), so a
    // steady-state collective allocates nothing. Contents are fully overwritten
    // before use; results are unchanged.
    static RECV_SCRATCH: std::cell::RefCell<Vec<f64>> = const { std::cell::RefCell::new(Vec::new()) };
    static COUNT_SCRATCH: std::cell::RefCell<(Vec<c_int>, Vec<c_int>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// Initialises MPI (single-threaded semantics: the library is called from the
/// thread that created the Universe) and finalises it on drop.
pub struct Universe {
    owned: bool,
}
impl Universe {
    pub fn init() -> Result<Self, MpiError> {
        let (mut up, mut down): (c_int, c_int) = (0, 0);
        // SAFETY: both calls only write the flag cells passed by reference.
        unsafe {
            check("MPI_Initialized", MPI_Initialized(&mut up))?;
            check("MPI_Finalized", MPI_Finalized(&mut down))?;
        }
        if down != 0 {
            return Err(MpiError::State("MPI already finalised"));
        }
        if up != 0 {
            return Ok(Self { owned: false });
        }
        // SAFETY: MPI_Init accepts null argc/argv (MPI-2 and later).
        unsafe {
            check(
                "MPI_Init",
                MPI_Init(std::ptr::null_mut(), std::ptr::null_mut()),
            )?;
        }
        Ok(Self { owned: true })
    }
    pub fn world(&self) -> World {
        World { handle: 0 }
    }
}
impl Drop for Universe {
    fn drop(&mut self) {
        if self.owned {
            // SAFETY: finalise exactly once, after init by this Universe.
            let _ = unsafe { MPI_Finalize() };
        }
    }
}

/// MPI_COMM_WORLD, or (inside a [`SubComm`]) a communicator made by
/// `MPI_Comm_split`. The handle is stored as an address so the type stays
/// `Send + Sync` (MPI is driven from one thread per process).
#[derive(Clone, Copy)]
pub struct World {
    /// 0: MPI_COMM_WORLD; otherwise the address of a split communicator
    /// owned by a live [`SubComm`].
    handle: usize,
}
/// A communicator from [`World::split`]; every [`World`] method applies to it
/// through `Deref`. Freed (`MPI_Comm_free`) on drop, which every member must
/// do (collective in MPI terms; the engine drops pools on every rank alike).
pub struct SubComm {
    world: World,
}
impl std::ops::Deref for SubComm {
    type Target = World;
    fn deref(&self) -> &World {
        &self.world
    }
}
impl Drop for SubComm {
    fn drop(&mut self) {
        let mut handle = self.world.handle as Handle;
        // SAFETY: the handle came from MPI_Comm_split and is freed once here.
        let _ = unsafe { MPI_Comm_free(&mut handle) };
    }
}
/// Process-local Open MPI world identity for runtime adapter compatibility checks.
/// This address is never dereferenced or compared between processes.
pub fn world_identity() -> usize {
    std::ptr::addr_of!(ompi_mpi_comm_world) as usize
}

impl World {
    fn comm(&self) -> Handle {
        if self.handle != 0 {
            return self.handle as Handle;
        }
        // Only the address of the library's predefined object is taken.
        std::ptr::addr_of!(ompi_mpi_comm_world) as Handle
    }
    /// `MPI_Comm_split`: ranks with equal `color` form one communicator,
    /// ordered by `key` then by their rank here. Collective on this
    /// communicator; the result frees its handle on drop.
    pub fn split(&self, color: usize, key: usize) -> Result<SubComm, MpiError> {
        let mut out: Handle = std::ptr::null_mut();
        // SAFETY: valid communicator; `out` receives the new handle, which the
        // returned SubComm owns and frees exactly once.
        check("MPI_Comm_split", unsafe {
            MPI_Comm_split(
                self.comm(),
                count(color, "split color")?,
                count(key, "split key")?,
                &mut out,
            )
        })?;
        if out.is_null() {
            return Err(MpiError::State(
                "MPI_Comm_split returned a null communicator",
            ));
        }
        Ok(SubComm {
            world: World {
                handle: out as usize,
            },
        })
    }
    fn double(&self) -> Handle {
        std::ptr::addr_of!(ompi_mpi_double) as Handle
    }
    #[allow(dead_code)]
    fn op_sum(&self) -> Handle {
        std::ptr::addr_of!(ompi_mpi_op_sum) as Handle
    }
    pub fn rank(&self) -> usize {
        let mut r: c_int = 0;
        // SAFETY: valid communicator, result cell passed by reference.
        let _ = unsafe { MPI_Comm_rank(self.comm(), &mut r) };
        r.max(0) as usize
    }
    pub fn size(&self) -> usize {
        let mut s: c_int = 1;
        // SAFETY: valid communicator, result cell passed by reference.
        let _ = unsafe { MPI_Comm_size(self.comm(), &mut s) };
        s.max(1) as usize
    }
    pub fn barrier(&self) -> Result<(), MpiError> {
        // SAFETY: valid communicator.
        check("MPI_Barrier", unsafe { MPI_Barrier(self.comm()) })
    }
    pub fn wtime(&self) -> f64 {
        // SAFETY: no arguments.
        unsafe { MPI_Wtime() }
    }
    pub fn bcast_f64(&self, data: &mut [f64], root: usize) -> Result<(), MpiError> {
        if root >= self.size() {
            return Err(MpiError::Shape("root out of range"));
        }
        // SAFETY: the buffer holds `data.len()` doubles and is uniquely borrowed.
        check("MPI_Bcast", unsafe {
            MPI_Bcast(
                data.as_mut_ptr().cast(),
                count(data.len(), "bcast count")?,
                self.double(),
                root as c_int,
                self.comm(),
            )
        })
    }
    pub fn allgatherv_f64(
        &self,
        local: &[f64],
        counts: &[usize],
        out: &mut [f64],
    ) -> Result<(), MpiError> {
        let size = self.size();
        if counts.len() != size
            || counts[self.rank()] != local.len()
            || counts.iter().sum::<usize>() != out.len()
        {
            return Err(MpiError::Shape("allgatherv counts"));
        }
        COUNT_SCRATCH.with(|scratch| {
            let (rc, displs) = &mut *scratch.borrow_mut();
            rc.clear();
            displs.clear();
            let mut at = 0;
            for &c in counts {
                rc.push(count(c, "allgatherv count")?);
                displs.push(count(at, "allgatherv displacement")?);
                at += c;
            }
            // SAFETY: counts/displacements describe disjoint slices of `out`, whose
            // length equals their sum; `local` holds counts[rank] doubles; all
            // buffers are borrowed for the call.
            check("MPI_Allgatherv", unsafe {
                MPI_Allgatherv(
                    local.as_ptr().cast(),
                    count(local.len(), "allgatherv send count")?,
                    self.double(),
                    out.as_mut_ptr().cast(),
                    rc.as_ptr(),
                    displs.as_ptr(),
                    self.double(),
                    self.comm(),
                )
            })
        })
    }
    /// Elementwise sum over ranks added in rank order after an allgather
    /// (bitwise independent of the library's reduction tree).
    pub fn ordered_sum_f64(&self, local: &[f64], out: &mut [f64]) -> Result<(), MpiError> {
        if out.len() != local.len() {
            return Err(MpiError::Shape("ordered_sum lengths"));
        }
        let size = self.size();
        let n = local.len();
        let counts = vec![n; size];
        let mut all = vec![0.0; n * size];
        self.allgatherv_f64(local, &counts, &mut all)?;
        for (i, o) in out.iter_mut().enumerate() {
            let mut s = 0.0;
            for r in 0..size {
                s += all[r * n + i];
            }
            *o = s;
        }
        Ok(())
    }
    /// Fixed-order binomial-tree sum: at step s = 1, 2, 4, ... a rank with bit s set
    /// sends its partial sum to rank - s, which adds the incoming partial AFTER its
    /// own (acc = acc + incoming); rank 0 then broadcasts. For a fixed rank count
    /// the association is a fixed function of the rank, so every rank returns
    /// the same bits on every run, with 2 log2(P) small messages instead of the
    /// P-fold data volume of `ordered_sum_f64`.
    pub fn tree_sum_f64(&self, local: &[f64], out: &mut [f64]) -> Result<(), MpiError> {
        if out.len() != local.len() {
            return Err(MpiError::Shape("tree_sum lengths"));
        }
        let (rank, size) = (self.rank(), self.size());
        let n = count(local.len(), "tree_sum count")?;
        out.copy_from_slice(local);
        let pattern = crate::tree_sum_pattern();
        let halving = size.is_power_of_two()
            && pattern == crate::TreeSum::HalvingDoubling
            && local.len() >= crate::halving_min_doubles_for(size);
        let doubling = size.is_power_of_two() && pattern != crate::TreeSum::Binomial;
        RECV_SCRATCH.with(|scratch| {
            let incoming = &mut *scratch.borrow_mut();
            if incoming.len() < local.len() {
                incoming.resize(local.len(), 0.0);
            }
            if halving {
                self.halving_doubling_steps(rank, size, out, &mut incoming[..local.len()])
            } else if doubling {
                self.doubling_steps(rank, size, n, out, &mut incoming[..local.len()])
            } else {
                self.tree_steps(rank, size, n, out, &mut incoming[..local.len()])
            }
        })?;
        if doubling {
            Ok(())
        } else {
            self.bcast_f64(out, 0)
        }
    }
    /// Recursive-doubling rounds of `tree_sum_f64` (P a power of two): in round s
    /// rank r exchanges its partial with r XOR s and both form (lower partner's
    /// partial) + (higher partner's partial), the association of the binomial
    /// tree (`crate::recursive_doubling_associate`), so the bits equal the
    /// binomial reduce plus broadcast on every rank.
    fn doubling_steps(
        &self,
        rank: usize,
        size: usize,
        n: c_int,
        out: &mut [f64],
        incoming: &mut [f64],
    ) -> Result<(), MpiError> {
        let mut step = 1;
        while step < size {
            let partner = (rank ^ step) as c_int;
            // SAFETY: `out` and `incoming` hold n doubles each and do not overlap;
            // both are borrowed for the blocking call; the null status pointer is
            // MPI_STATUS_IGNORE in the Open MPI ABI.
            check("MPI_Sendrecv", unsafe {
                MPI_Sendrecv(
                    out.as_ptr().cast(),
                    n,
                    self.double(),
                    partner,
                    7002,
                    incoming.as_mut_ptr().cast(),
                    n,
                    self.double(),
                    partner,
                    7002,
                    self.comm(),
                    std::ptr::null_mut(),
                )
            })?;
            // IEEE addition is commutative, so own + incoming has the bits of
            // (lower partial) + (higher partial) on both partners.
            for (a, b) in out.iter_mut().zip(incoming.iter()) {
                *a += *b;
            }
            step <<= 1;
        }
        Ok(())
    }
    /// Halving/doubling rounds of `tree_sum_f64` (REL-TREE-RHD, P a power of
    /// two): a reduce-scatter by recursive halving with partners rank XOR 1, 2,
    /// 4, ... (both partners hold the same segment; the rank with the round's bit
    /// clear keeps its lower half, see `crate::halving_split`) and own + incoming
    /// on the kept half, then an allgather by recursive doubling in reverse order
    /// (copies only). The association equals recursive doubling element by
    /// element (`crate::halving_doubling_associate`), so the bits equal the
    /// binomial reduce plus broadcast on every rank.
    fn halving_doubling_steps(
        &self,
        rank: usize,
        size: usize,
        out: &mut [f64],
        incoming: &mut [f64],
    ) -> Result<(), MpiError> {
        // log2(P) <= 63 rounds: the segment before each round.
        let mut parents = [(0usize, 0usize); 64];
        let mut rounds = 0;
        let (mut lo, mut hi) = (0, out.len());
        let mut step = 1;
        while step < size {
            let (keep, send) = crate::halving_split(lo, hi, rank & step != 0);
            let partner = (rank ^ step) as c_int;
            let (ns, nk) = (
                count(send.1 - send.0, "tree_sum segment")?,
                count(keep.1 - keep.0, "tree_sum segment")?,
            );
            // SAFETY: the send range lies inside `out`, the receive buffer is the
            // first keep-length doubles of `incoming` (as long as `out`), the two
            // buffers do not overlap, both live through the blocking call; the
            // partner sends exactly the length of this rank's kept half (same
            // segment, opposite half); the null status pointer is
            // MPI_STATUS_IGNORE in the Open MPI ABI.
            check("MPI_Sendrecv", unsafe {
                MPI_Sendrecv(
                    out[send.0..send.1].as_ptr().cast(),
                    ns,
                    self.double(),
                    partner,
                    7003,
                    incoming.as_mut_ptr().cast(),
                    nk,
                    self.double(),
                    partner,
                    7003,
                    self.comm(),
                    std::ptr::null_mut(),
                )
            })?;
            // IEEE addition is commutative: own + incoming has the bits of
            // (lower partner's partial) + (higher partner's partial).
            for (a, b) in out[keep.0..keep.1].iter_mut().zip(incoming.iter()) {
                *a += *b;
            }
            parents[rounds] = (lo, hi);
            rounds += 1;
            (lo, hi) = keep;
            step <<= 1;
        }
        while rounds > 0 {
            rounds -= 1;
            step >>= 1;
            let parent = parents[rounds];
            // The partner kept the half this rank sent in that round.
            let (mine, other) = crate::halving_split(parent.0, parent.1, rank & step != 0);
            debug_assert_eq!(mine, (lo, hi));
            let partner = (rank ^ step) as c_int;
            let (ns, nr) = (
                count(hi - lo, "tree_sum segment")?,
                count(other.1 - other.0, "tree_sum segment")?,
            );
            let base = out.as_mut_ptr();
            // SAFETY: [lo, hi) and `other` are the two disjoint halves of the
            // parent segment inside `out` (pointer offsets in bounds, regions do
            // not overlap), so sending one while receiving into the other through
            // raw pointers of the same live exclusive borrow is sound for the
            // blocking call; the partner sends exactly `other` (its kept half).
            check("MPI_Sendrecv", unsafe {
                MPI_Sendrecv(
                    base.add(lo).cast_const().cast(),
                    ns,
                    self.double(),
                    partner,
                    7004,
                    base.add(other.0).cast(),
                    nr,
                    self.double(),
                    partner,
                    7004,
                    self.comm(),
                    std::ptr::null_mut(),
                )
            })?;
            (lo, hi) = parent;
        }
        Ok(())
    }
    /// The send/receive rounds of `tree_sum_f64` with a caller-owned receive buffer.
    fn tree_steps(
        &self,
        rank: usize,
        size: usize,
        n: c_int,
        out: &mut [f64],
        incoming: &mut [f64],
    ) -> Result<(), MpiError> {
        let mut step = 1;
        while step < size {
            if rank & step != 0 {
                // SAFETY: `out` holds n doubles, borrowed for the blocking call.
                check("MPI_Send", unsafe {
                    MPI_Send(
                        out.as_ptr().cast(),
                        n,
                        self.double(),
                        (rank - step) as c_int,
                        7001,
                        self.comm(),
                    )
                })?;
                break;
            } else if rank + step < size {
                // SAFETY: `incoming` holds n doubles; the null status pointer is
                // MPI_STATUS_IGNORE in the Open MPI ABI.
                check("MPI_Recv", unsafe {
                    MPI_Recv(
                        incoming.as_mut_ptr().cast(),
                        n,
                        self.double(),
                        (rank + step) as c_int,
                        7001,
                        self.comm(),
                        std::ptr::null_mut(),
                    )
                })?;
                for (a, b) in out.iter_mut().zip(incoming.iter()) {
                    *a += *b;
                }
            }
            step <<= 1;
        }
        Ok(())
    }
    pub fn alltoall_f64(
        &self,
        send: &[f64],
        block: usize,
        recv: &mut [f64],
    ) -> Result<(), MpiError> {
        let size = self.size();
        if send.len() != block * size || recv.len() != block * size {
            return Err(MpiError::Shape("alltoall lengths"));
        }
        // SAFETY: both buffers hold block * size doubles and are borrowed for the call.
        check("MPI_Alltoall", unsafe {
            MPI_Alltoall(
                send.as_ptr().cast(),
                count(block, "alltoall block")?,
                self.double(),
                recv.as_mut_ptr().cast(),
                count(block, "alltoall block")?,
                self.double(),
                self.comm(),
            )
        })
    }
}
