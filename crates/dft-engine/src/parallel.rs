//! Process-wide parallel communicator (ADR 0041). MPI is itself process-global
//! (one world per process), so the engine reads a registered communicator instead of
//! threading one through every option struct. Unset or one rank means the
//! threads-only path, which is bit-identical to a build without MPI.
use dft_mpi::{Collective, MpiError};
pub use dft_solvers::distributed_davidson::{
    REDUCTION_BUCKETS, reduced_solve_stats, reduction_stats, stage_calls, stage_seconds,
};
use std::{
    cell::RefCell,
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
};

type Shared = Arc<dyn Collective + Send + Sync>;
thread_local! {
    // Per thread: real MPI registers it on the calling (main) thread; the rank
    // simulator registers one per simulated rank.
    static COMM: RefCell<Option<Shared>> = const { RefCell::new(None) };
}
thread_local! {
    // Test-only per-thread override of the frozen M2 default (simulated ranks run on their own threads).
    static M2_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}
static DISTRIBUTED_ROWS_SOLVES: AtomicUsize = AtomicUsize::new(0);
static DISTRIBUTED_SOLVES: AtomicUsize = AtomicUsize::new(0);
// Per-operation call counts, payload bytes and wall nanoseconds spent inside
// collectives (allgatherv, tree_sum, bcast, alltoall, barrier), process-wide.
// Wall time only in the time mode of `BAANDI_STAGE_TIMERS` (default on; F21);
// calls and bytes always.
static CALLS: [AtomicUsize; 5] = [const { AtomicUsize::new(0) }; 5];
static NANOS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static BYTES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const OPS: [&str; 5] = ["allgatherv", "tree_sum", "bcast", "alltoall", "barrier"];

/// (operation, calls, seconds) for every collective used so far (seconds 0
/// with `BAANDI_STAGE_TIMERS=off`).
pub fn collective_stats() -> Vec<(&'static str, usize, f64)> {
    (0..5)
        .map(|i| {
            (
                OPS[i],
                CALLS[i].load(Ordering::Relaxed),
                NANOS[i].load(Ordering::Relaxed) as f64 * 1e-9,
            )
        })
        .collect()
}

/// (operation, payload bytes of this rank) for every collective so far: the
/// f64 buffer each call delivers on this rank (allgatherv: the gathered output;
/// tree_sum: the summed vector; bcast: the broadcast buffer; alltoall: the send
/// buffer; barrier: 0), 8 bytes per value. A volume measure for the
/// communication model, not wire traffic (which depends on the algorithm).
pub fn collective_bytes() -> Vec<(&'static str, u64)> {
    (0..5)
        .map(|i| (OPS[i], BYTES[i].load(Ordering::Relaxed)))
        .collect()
}

fn timed<R>(op: usize, values: usize, f: impl FnOnce() -> R) -> R {
    let arrival = dft_numerics::stage_clock::arrival::begin();
    let start = dft_numerics::stage_clock::start();
    let r = f();
    dft_numerics::stage_clock::arrival::end(arrival, op, 8 * values);
    CALLS[op].fetch_add(1, Ordering::Relaxed);
    BYTES[op].fetch_add(8 * values as u64, Ordering::Relaxed);
    let ns = dft_numerics::stage_clock::elapsed_ns(start);
    if start.is_some() {
        NANOS[op].fetch_add(ns, Ordering::Relaxed);
    }
    // Per-thread mirror for the phase profile (`crate::profile`).
    dft_numerics::stage_clock::local::add(dft_numerics::stage_clock::local::COLLECTIVE + op, ns);
    // Per run stage and inside distributed H applications (BAANDI_DAVIDSON_STAGES=on;
    // off: one relaxed load).
    dft_numerics::work_timers::collective(op, ns);
    r
}

/// Stick-row distributed Davidson with distributed density/XC/energy (MPI stages
/// M2c and M2d): default ON with two or more ranks since the adoption rule (dev08
/// MPI-M2D: np=8 12.782 s against M1 18.366 s and the threads-only 12.585 s, zero
/// violations). Overridable for the
/// calling thread by `set_m2_override` (tests).
pub fn m2_enabled() -> bool {
    M2_OVERRIDE.with(|o| o.get()).unwrap_or(true)
}

/// (counter name, value) list and (stage name, seconds) list.
pub type M2Stats = (Vec<(String, usize)>, Vec<(String, f64)>);

/// Proof-of-branch counters and stage seconds of the M2 path in this process:
/// (counters, stages). Counters: `rows_solves` (M2c eigensolves), the distributed
/// operator's `batched_applies` / `unbatched_applies` / `applied_columns` /
/// `band_density_builds` / `nonlocal_energy_evaluations`, and the engine's M2d
/// `density_builds` / `xc_evaluations` / `nonlocal_energy_audits` /
/// `screen_integrals`. Stages: operator `apply_*`, `band_densities`,
/// `nonlocal_energy`, `gather_planes` and engine `density`, `xc`,
/// `nonlocal_energy`, `screen_integrals` (engine stages include the operator
/// work they call; operator stages are named `op.*`).
#[cfg(feature = "strict-oracle")]
pub fn m2_stats() -> M2Stats {
    let (op_counts, op_stages) = dft_physics::distributed_real_gamma::m2_counters();
    let (engine_counts, engine_stages) = crate::m2::stats();
    let mut counts = vec![("rows_solves".to_string(), distributed_rows_solves())];
    counts.extend(op_counts.into_iter().map(|(n, v)| (n.to_string(), v)));
    counts.extend(engine_counts.into_iter().map(|(n, v)| (n.to_string(), v)));
    // M2-OWNED: gathers, redistributions and copies of the owned fields.
    let (owned_counts, owned_stages) = crate::grid_dist::owned_stats();
    counts.extend(owned_counts);
    let mut stages: Vec<(String, f64)> = engine_stages
        .into_iter()
        .map(|(n, v)| (n.to_string(), v))
        .collect();
    stages.extend(op_stages.into_iter().map(|(n, v)| (format!("op.{n}"), v)));
    stages.extend(owned_stages);
    (counts, stages)
}

/// Override the frozen M2 default for the calling thread (tests); `None` restores the frozen default.
pub fn set_m2_override(value: Option<bool>) {
    M2_OVERRIDE.with(|o| o.set(value));
}

/// Number of eigensolves that ran on the M2c stick-row path in this process.
pub fn distributed_rows_solves() -> usize {
    DISTRIBUTED_ROWS_SOLVES.load(Ordering::Relaxed)
}

#[cfg(feature = "strict-oracle")]
pub(crate) fn count_distributed_rows_solve() {
    DISTRIBUTED_ROWS_SOLVES.fetch_add(1, Ordering::Relaxed);
}

/// Register (or clear) the communicator of the calling thread.
pub fn set_communicator(comm: Option<Shared>) {
    COMM.with(|c| *c.borrow_mut() = comm);
}

/// Run a root-only phase without entering the calling thread's MPI collectives.
/// Restore the exact communicator on return or unwind, including nested scopes.
/// This does not initialize/finalize MPI or change another thread's registration.
pub fn without_communicator<T>(work: impl FnOnce() -> T) -> T {
    struct Restore(Option<Shared>);
    impl Drop for Restore {
        fn drop(&mut self) {
            COMM.with(|c| *c.borrow_mut() = self.0.take());
        }
    }
    let _restore = Restore(COMM.with(|c| c.borrow_mut().take()));
    work()
}

/// Number of eigensolves that ran on the distributed path in this process.
pub fn distributed_solves() -> usize {
    DISTRIBUTED_SOLVES.load(Ordering::Relaxed)
}

#[cfg(feature = "strict-oracle")]
pub(crate) fn count_distributed_solve() {
    DISTRIBUTED_SOLVES.fetch_add(1, Ordering::Relaxed);
}

/// A cloneable handle that forwards every collective to the registered communicator.
#[derive(Clone)]
pub struct SharedComm(Shared);

impl SharedComm {
    /// The registered communicator when it has two or more ranks.
    pub fn active() -> Option<Self> {
        COMM.with(|c| {
            c.borrow()
                .as_ref()
                .filter(|c| c.size() > 1)
                .map(|c| Self(c.clone()))
        })
    }
}

impl Collective for SharedComm {
    fn rank(&self) -> usize {
        self.0.rank()
    }
    fn size(&self) -> usize {
        self.0.size()
    }
    fn barrier(&self) -> Result<(), MpiError> {
        timed(4, 0, || self.0.barrier())
    }
    fn allgatherv_f64(
        &self,
        local: &[f64],
        counts: &[usize],
        out: &mut [f64],
    ) -> Result<(), MpiError> {
        let values = out.len();
        timed(0, values, || self.0.allgatherv_f64(local, counts, out))
    }
    fn tree_sum_f64(&self, local: &[f64], out: &mut [f64]) -> Result<(), MpiError> {
        timed(1, local.len(), || self.0.tree_sum_f64(local, out))
    }
    fn bcast_f64(&self, data: &mut [f64], root: usize) -> Result<(), MpiError> {
        let values = data.len();
        timed(2, values, || self.0.bcast_f64(data, root))
    }
    fn alltoall_f64(&self, send: &[f64], block: usize, recv: &mut [f64]) -> Result<(), MpiError> {
        timed(3, send.len(), || self.0.alltoall_f64(send, block, recv))
    }
    fn split(&self, color: usize, key: usize) -> Result<dft_mpi::Comm, MpiError> {
        self.0.split(color, key)
    }
}

// Trace regression exercises the same wrapper as every engine collective.
// No wall-time performance assertion; times only establish causal ordering.
#[cfg(test)]
mod arrival_tests {
    use super::*;
    use dft_numerics::stage_clock::arrival;
    use dft_numerics::switches::RunConfig;

    #[test]
    fn root_only_scope_restores_exact_communicator_after_error_and_unwind() {
        dft_mpi::simulate(3, |rank| {
            let registered: Shared = Arc::new(rank.clone());
            set_communicator(Some(registered.clone()));
            let result = without_communicator(|| {
                assert!(SharedComm::active().is_none());
                without_communicator(|| {
                    assert!(SharedComm::active().is_none());
                });
                assert!(SharedComm::active().is_none());
                Err::<(), _>("root preparation failed")
            });
            assert_eq!(result, Err("root preparation failed"));
            COMM.with(|c| assert!(Arc::ptr_eq(c.borrow().as_ref().unwrap(), &registered)));

            let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                without_communicator(|| panic!("root-only unwind fixture"));
            }));
            assert!(panic.is_err());
            COMM.with(|c| assert!(Arc::ptr_eq(c.borrow().as_ref().unwrap(), &registered)));
            let comm = SharedComm::active().unwrap();
            let mut sum = [0.];
            comm.tree_sum_f64(&[comm.rank() as f64 + 1.], &mut sum)
                .unwrap();
            assert_eq!(sum, [6.]);
            set_communicator(None);
            without_communicator(|| assert!(SharedComm::active().is_none()));
            assert!(SharedComm::active().is_none());
        });
    }

    #[test]
    fn arrival_trace_preserves_collectives_and_rank_wire_bits() {
        for (on, clocks) in [("off", "off"), ("on", "off"), ("on", "on")] {
            let records = dft_mpi::simulate(3, |rank| {
                let cfg = RunConfig::from_pairs(&[
                    ("collective_trace", on),
                    ("phase_profile", "on"),
                    ("stage_timers", clocks),
                ])
                .unwrap();
                let _scope = cfg.enter();
                arrival::initialize();
                set_communicator(Some(Arc::new(rank.clone())));
                let comm = SharedComm::active().unwrap();
                arrival::map_begin();
                arrival::stage(301, 0, 7, 56);
                let mut gathered = [0.; 3];
                comm.allgatherv_f64(&[comm.rank() as f64], &[1; 3], &mut gathered)
                    .unwrap();
                assert_eq!(gathered, [0., 1., 2.]);
                let mut sum = [0.];
                comm.tree_sum_f64(&[comm.rank() as f64 + 1.], &mut sum)
                    .unwrap();
                assert_eq!(sum, [6.]);
                let mut broadcast = [if comm.rank() == 0 { 7. } else { 0. }];
                comm.bcast_f64(&mut broadcast, 0).unwrap();
                assert_eq!(broadcast, [7.]);
                let mut received = [0.; 3];
                comm.alltoall_f64(&[comm.rank() as f64; 3], 1, &mut received)
                    .unwrap();
                assert_eq!(received, gathered);
                comm.barrier().unwrap();
                arrival::map_commit(2);
                let mut trace = arrival::take();
                if on == "on" {
                    assert_eq!(trace.events.len(), 5);
                    assert_eq!(
                        trace.events.iter().map(|e| e[3]).collect::<Vec<_>>(),
                        [0, 1, 2, 3, 4]
                    );
                    assert_eq!(trace.events[0][7], 301);
                    assert!(trace.events.iter().all(|e| e[1] == 2));
                    assert_eq!(trace.timed, clocks == "on");
                    if clocks == "off" {
                        assert!(trace.events.iter().all(|e| e[5] == 0 && e[6] == 0));
                    }
                    // Lossless limb transport well above f64's exact integer range.
                    trace.epoch_ns = (1u64 << 60) + comm.rank() as u64;
                } else {
                    assert!(trace.events.is_empty());
                }
                assert_eq!(arrival::decode(&arrival::encode(&trace)), trace);
                let mine = crate::profile::RankProfile {
                    rank: comm.rank(),
                    buckets: Default::default(),
                    wall: 0.,
                    arrival: trace.clone(),
                };
                let all = crate::profile::gather(&comm, &mine).unwrap();
                if on == "on" {
                    assert_eq!(all[comm.rank()].arrival, trace);
                    assert_eq!(all[2].arrival.epoch_ns, (1u64 << 60) + 2);
                }
                set_communicator(None);
                trace
            });
            assert!(
                records
                    .iter()
                    .all(|r| r.events.len() == if on == "on" { 5 } else { 0 })
            );
        }
    }
}

#[cfg(feature = "strict-oracle")]
pub(crate) mod tuning;
