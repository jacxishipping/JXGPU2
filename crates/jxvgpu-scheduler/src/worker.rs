use std::cell::UnsafeCell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_deque::Worker;
use jxvgpu_core::{JxError, JxResult};

use crate::affinity::pin_current_thread_to_core;
use crate::policy::SchedulerConfig;
use crate::task::{QueuedTask, TaskReceipt, TaskStatus};
use crate::work_queue::PriorityWorkQueue;
use crate::work_stealing::WorkStealingRing;

/// Number of low bits of [`ForkJoinSlot::job`] that count unclaimed chunks.
const CLAIM_BITS: u32 = 24;
const CLAIM_MASK: u64 = (1 << CLAIM_BITS) - 1;
/// Largest chunk count one fork-join job can hold.
pub(crate) const MAX_FORK_JOIN_CHUNKS: usize = CLAIM_MASK as usize;

/// Zero-allocation fork-join job descriptor: `num_chunks` ranges of `step` items over
/// `[0, total_items)`, executed through `trampoline(fn_ptr, start, end)`.
#[derive(Clone, Copy)]
pub(crate) struct ForkJoinPayload {
    pub total_items: usize,
    pub step: usize,
    pub num_chunks: usize,
    pub fn_ptr: *const (),
    pub trampoline: fn(*const (), usize, usize) -> JxResult<()>,
}

impl Default for ForkJoinPayload {
    fn default() -> Self {
        fn noop(_: *const (), _: usize, _: usize) -> JxResult<()> {
            Ok(())
        }
        Self {
            total_items: 0,
            step: 1,
            num_chunks: 0,
            fn_ptr: std::ptr::null(),
            trampoline: noop,
        }
    }
}

/// Dynamic-claim fork-join slot shared by the dispatching thread and the workers.
///
/// The dispatcher (holding `dispatch_lock`) writes `payload`, sets `pending` to the chunk count
/// and publishes `job = (generation << CLAIM_BITS) | num_chunks`. Every participant, including
/// the dispatcher, claims one chunk at a time by CAS-decrementing the low bits of `job`, so a
/// preempted or slower thread only delays the chunk it currently holds.
///
/// SAFETY invariant: `payload` (and the closure behind `fn_ptr`) is only read after a successful
/// claim. A claimed chunk keeps `pending` non-zero until `finish_chunk`, and the dispatcher
/// neither rewrites `payload` nor releases the closure before it has observed `pending == 0`.
/// The generation in the high bits of `job` makes a claim attempt against a finished job fail.
pub(crate) struct ForkJoinSlot {
    pub dispatch_lock: Mutex<()>,
    pub job: AtomicU64,
    /// Chunks of the current job that have not finished yet (claimed or unclaimed).
    pub pending: AtomicUsize,
    /// Number of fork-join-participating workers (`0..num_workers-1`) currently parked in wait_for_work_if.
    /// Excluded for worker `num_workers - 1` so it stays parked without triggering `wake_sleepers()` syscalls.
    pub fj_sleepers: AtomicUsize,
    pub payload: UnsafeCell<ForkJoinPayload>,
    pub first_err: Mutex<Option<JxError>>,
    pub done_mu: Mutex<()>,
    pub done_cvar: Condvar,
}

// SAFETY: `payload` has a single writer (the `dispatch_lock` holder, while `pending == 0`) and
// is read only by threads holding a claimed chunk; see the invariant on `ForkJoinSlot`.
unsafe impl Send for ForkJoinSlot {}
unsafe impl Sync for ForkJoinSlot {}

impl ForkJoinSlot {
    pub fn new() -> Self {
        Self {
            dispatch_lock: Mutex::new(()),
            job: AtomicU64::new(0),
            pending: AtomicUsize::new(0),
            fj_sleepers: AtomicUsize::new(0),
            payload: UnsafeCell::new(ForkJoinPayload::default()),
            first_err: Mutex::new(None),
            done_mu: Mutex::new(()),
            done_cvar: Condvar::new(),
        }
    }

    /// Publishes a new job. The caller holds `dispatch_lock` and has observed `pending == 0`.
    pub fn publish(&self, payload: ForkJoinPayload) {
        debug_assert!(payload.num_chunks <= MAX_FORK_JOIN_CHUNKS);
        // SAFETY: no chunk of the previous job is claimed or running (`pending == 0`), so no
        // other thread reads `payload` until the `job` store below.
        unsafe {
            *self.payload.get() = payload;
        }
        self.pending.store(payload.num_chunks, Ordering::Release);
        let generation = (self.job.load(Ordering::Relaxed) >> CLAIM_BITS).wrapping_add(1);
        self.job.store(
            (generation << CLAIM_BITS) | payload.num_chunks as u64,
            Ordering::SeqCst,
        );
    }

    /// True while the current job still has chunks nobody has claimed.
    #[inline]
    pub fn has_unclaimed(&self) -> bool {
        self.job.load(Ordering::SeqCst) & CLAIM_MASK != 0
    }

    /// Claims one chunk of the current job and returns its item range.
    #[inline]
    pub fn try_claim(&self) -> Option<(ForkJoinPayload, usize, usize)> {
        let mut cur = self.job.load(Ordering::Acquire);
        loop {
            let unclaimed = (cur & CLAIM_MASK) as usize;
            if unclaimed == 0 {
                return None;
            }
            match self
                .job
                .compare_exchange_weak(cur, cur - 1, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => {
                    // SAFETY: the claim succeeded, so `payload` belongs to the job this chunk
                    // was claimed from and stays untouched until `finish_chunk`.
                    let p = unsafe { *self.payload.get() };
                    let start = (p.num_chunks - unclaimed) * p.step;
                    let end = (start + p.step).min(p.total_items);
                    return Some((p, start, end));
                }
                Err(actual) => cur = actual,
            }
        }
    }

    /// Marks one claimed chunk as finished and wakes the dispatcher after the last one.
    #[inline]
    pub fn finish_chunk(&self) {
        if self.pending.fetch_sub(1, Ordering::AcqRel) == 1 {
            // Wake the dispatcher if it parked on `done_cvar` after spinning.
            let _g = self.done_mu.lock();
            self.done_cvar.notify_one();
        }
    }

    /// Withdraws every chunk nobody has claimed yet (used when the dispatcher unwinds).
    pub fn cancel_unclaimed(&self) {
        let mut cur = self.job.load(Ordering::Acquire);
        loop {
            let unclaimed = cur & CLAIM_MASK;
            if unclaimed == 0 {
                return;
            }
            match self.job.compare_exchange_weak(
                cur,
                cur - unclaimed,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.pending.fetch_sub(unclaimed as usize, Ordering::AcqRel);
                    return;
                }
                Err(actual) => cur = actual,
            }
        }
    }

    pub fn record_error(&self, err: JxError) {
        if let Ok(mut slot) = self.first_err.lock() {
            if slot.is_none() {
                *slot = Some(err);
            }
        }
    }

    /// Worker side: runs claimed chunks until none are left. Returns whether any chunk ran.
    #[inline]
    pub fn run_worker_chunks(&self) -> bool {
        let mut ran = false;
        while let Some((p, start, end)) = self.try_claim() {
            ran = true;
            match catch_unwind(AssertUnwindSafe(|| (p.trampoline)(p.fn_ptr, start, end))) {
                Ok(Ok(())) => {}
                Ok(Err(e)) => self.record_error(e),
                Err(_) => self.record_error(JxError::Device(
                    "parallel_for worker panicked during execution".into(),
                )),
            }
            self.finish_chunk();
        }
        ran
    }
}

pub(crate) struct SharedWorkerContext {
    pub config: SchedulerConfig,
    pub priority_queue: Arc<PriorityWorkQueue>,
    pub steal_ring: WorkStealingRing<QueuedTask>,
    pub fork_join: ForkJoinSlot,
    pub queued_tasks: AtomicUsize,
    pub shutdown: AtomicBool,
    pub active_workers: AtomicUsize,
    pub completed_tasks: AtomicU64,
    pub failed_tasks: AtomicU64,
    pub cancelled_tasks: AtomicU64,
}

pub(crate) fn spawn_worker_thread(
    worker_index: usize,
    local_deque: Worker<QueuedTask>,
    ctx: Arc<SharedWorkerContext>,
) -> JoinHandle<()> {
    thread::Builder::new()
        .name(format!("jxvgpu-worker-{worker_index}"))
        .spawn(move || {
            if ctx.config.enable_core_affinity {
                let _ = pin_current_thread_to_core(worker_index);
            }

            let participates_in_fj = worker_index + 1 < ctx.config.num_workers;
            let spin_limit = if participates_in_fj {
                ctx.config.spin_iters()
            } else {
                0
            };
            let mut idle_spins = 0u32;

            while !ctx.shutdown.load(Ordering::Acquire) {
                if participates_in_fj && ctx.fork_join.run_worker_chunks() {
                    idle_spins = 0;
                    continue;
                }

                let next_task = ctx
                    .priority_queue
                    .try_pop()
                    .or_else(|| ctx.steal_ring.pop_or_steal(&local_deque, worker_index));

                if let Some(task) = next_task {
                    ctx.queued_tasks.fetch_sub(1, Ordering::AcqRel);
                    idle_spins = 0;
                    execute_task(worker_index, task, &ctx);
                } else if idle_spins < spin_limit {
                    idle_spins += 1;
                    std::hint::spin_loop();
                } else {
                    if participates_in_fj {
                        ctx.fork_join.fj_sleepers.fetch_add(1, Ordering::SeqCst);
                    }
                    ctx.priority_queue.wait_for_work_if(
                        || {
                            !ctx.shutdown.load(Ordering::Acquire)
                                && ctx.queued_tasks.load(Ordering::SeqCst) == 0
                                && (!participates_in_fj || !ctx.fork_join.has_unclaimed())
                        },
                        Duration::from_millis(2),
                    );
                    if participates_in_fj {
                        ctx.fork_join.fj_sleepers.fetch_sub(1, Ordering::SeqCst);
                    }
                    idle_spins = 0;
                }
            }

            // Drain any in-flight fork-join generation and queued tasks on shutdown so callers never hang.
            if participates_in_fj {
                ctx.fork_join.run_worker_chunks();
            }
            while let Some(task) = ctx
                .priority_queue
                .try_pop()
                .or_else(|| ctx.steal_ring.pop_or_steal(&local_deque, worker_index))
            {
                ctx.queued_tasks.fetch_sub(1, Ordering::AcqRel);
                execute_task(worker_index, task, &ctx);
            }
        })
        .expect("failed to spawn jxvgpu worker thread")
}

fn execute_task(worker_index: usize, task: QueuedTask, ctx: &SharedWorkerContext) {
    let queue_wait_us = task.enqueued_at.elapsed().as_micros() as u64;

    if task.handle.cancellation_token().is_cancelled() {
        ctx.cancelled_tasks.fetch_add(1, Ordering::Relaxed);
        task.handle.complete(TaskReceipt {
            id: task.id,
            name: task.name,
            priority: task.priority,
            status: TaskStatus::Cancelled,
            queue_wait_us,
            execution_us: 0,
            worker_index,
            error: Some("cancelled before execution".to_string()),
        });
        return;
    }

    if let Some(limit) = task.timeout {
        if task.enqueued_at.elapsed() > limit {
            ctx.failed_tasks.fetch_add(1, Ordering::Relaxed);
            task.handle.complete(TaskReceipt {
                id: task.id,
                name: task.name,
                priority: task.priority,
                status: TaskStatus::TimedOut,
                queue_wait_us,
                execution_us: 0,
                worker_index,
                error: Some("timed out while waiting in queue".to_string()),
            });
            return;
        }
    }

    ctx.active_workers.fetch_add(1, Ordering::Relaxed);
    task.handle.mark_running();
    let started = Instant::now();
    let token = task.handle.cancellation_token().clone();

    let outcome = catch_unwind(AssertUnwindSafe(|| (task.job)(&token)));
    let execution_us = started.elapsed().as_micros() as u64;
    ctx.active_workers.fetch_sub(1, Ordering::Relaxed);

    let timed_out = task.timeout.is_some_and(|limit| started.elapsed() > limit);

    let (status, error) = match outcome {
        Ok(Ok(())) if token.is_cancelled() => {
            ctx.cancelled_tasks.fetch_add(1, Ordering::Relaxed);
            (
                TaskStatus::Cancelled,
                Some("cancelled during execution".to_string()),
            )
        }
        Ok(Ok(())) if timed_out => {
            ctx.failed_tasks.fetch_add(1, Ordering::Relaxed);
            (
                TaskStatus::TimedOut,
                Some("exceeded execution timeout".to_string()),
            )
        }
        Ok(Ok(())) => {
            ctx.completed_tasks.fetch_add(1, Ordering::Relaxed);
            (TaskStatus::Completed, None)
        }
        Ok(Err(e)) => {
            ctx.failed_tasks.fetch_add(1, Ordering::Relaxed);
            (TaskStatus::Failed, Some(e.to_string()))
        }
        Err(_) => {
            ctx.failed_tasks.fetch_add(1, Ordering::Relaxed);
            (
                TaskStatus::Failed,
                Some("task panicked during execution".to_string()),
            )
        }
    };

    task.handle.complete(TaskReceipt {
        id: task.id,
        name: task.name,
        priority: task.priority,
        status,
        queue_wait_us,
        execution_us,
        worker_index,
        error,
    });
}
