use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use jxvgpu_core::{JxError, JxResult};

use crate::policy::{SchedulerConfig, SchedulingPolicy};
use crate::task::{CancellationToken, QueuedTask, TaskHandle, TaskId, TaskPriority, TaskReceipt};
use crate::work_queue::PriorityWorkQueue;
use crate::work_stealing::WorkStealingRing;
use crate::worker::{
    spawn_worker_thread, ForkJoinPayload, ForkJoinSlot, SharedWorkerContext, MAX_FORK_JOIN_CHUNKS,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutorMetrics {
    pub policy: SchedulingPolicy,
    pub num_workers: usize,
    pub active_workers: usize,
    pub queue_depth: usize,
    pub max_queue_depth: usize,
    pub completed_tasks: u64,
    pub failed_tasks: u64,
    pub cancelled_tasks: u64,
}

/// Multithreaded work-stealing execution engine for a virtual compute device.
pub struct ParallelExecutor {
    shared: Arc<SharedWorkerContext>,
    next_task_id: AtomicU64,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl std::fmt::Debug for ParallelExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParallelExecutor")
            .field("metrics", &self.metrics())
            .finish()
    }
}

impl ParallelExecutor {
    pub fn new(config: SchedulerConfig) -> Self {
        let num_workers = config.num_workers.max(1);
        let priority_queue = Arc::new(PriorityWorkQueue::new(config.max_queue_depth));
        let (steal_ring, local_deques) = WorkStealingRing::new(num_workers);

        let shared = Arc::new(SharedWorkerContext {
            config,
            priority_queue,
            steal_ring,
            fork_join: ForkJoinSlot::new(),
            queued_tasks: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            active_workers: AtomicUsize::new(0),
            completed_tasks: AtomicU64::new(0),
            failed_tasks: AtomicU64::new(0),
            cancelled_tasks: AtomicU64::new(0),
        });

        let mut handles = Vec::with_capacity(num_workers);
        for (idx, deque) in local_deques.into_iter().enumerate() {
            handles.push(spawn_worker_thread(idx, deque, Arc::clone(&shared)));
        }

        Self {
            shared,
            next_task_id: AtomicU64::new(1),
            workers: Mutex::new(handles),
        }
    }

    pub fn num_workers(&self) -> usize {
        self.shared.config.num_workers
    }

    /// Submits an asynchronous compute job with priority and optional timeout.
    pub fn submit<F>(
        &self,
        name: impl Into<String>,
        priority: TaskPriority,
        timeout: Option<Duration>,
        job: F,
    ) -> JxResult<TaskHandle>
    where
        F: FnOnce(&CancellationToken) -> JxResult<()> + Send + 'static,
    {
        if self.shared.shutdown.load(Ordering::Acquire) {
            return Err(JxError::Device("executor is shutting down".into()));
        }

        let max_depth = self.shared.priority_queue.max_depth();
        // Reserve a unified queue slot atomically across both `steal_ring` and `priority_queue`
        // so `TaskPriority::Normal` cannot bypass backpressure.
        loop {
            let cur = self.shared.queued_tasks.load(Ordering::Acquire);
            if cur >= max_depth {
                return Err(JxError::ResourceLimitExceeded(format!(
                    "scheduler work queue full (depth {cur}/{max_depth}) — backpressure active"
                )));
            }
            if self
                .shared
                .queued_tasks
                .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                break;
            }
        }

        let id: TaskId = self.next_task_id.fetch_add(1, Ordering::Relaxed);
        let token = CancellationToken::new();
        let handle = TaskHandle::new(id, token);
        let effective_timeout = timeout.or(self.shared.config.default_timeout);

        let task = QueuedTask {
            id,
            name: name.into(),
            priority,
            enqueued_at: Instant::now(),
            timeout: effective_timeout,
            handle: handle.clone(),
            job: Box::new(job),
        };

        // Normal priority tasks use the lock-free work-stealing injector;
        // High/Low priority tasks use the strict priority queue.
        if priority == TaskPriority::Normal {
            self.shared.steal_ring.push_global(task);
            self.shared.priority_queue.wake_sleepers();
        } else if let Err(e) = self.shared.priority_queue.push(task) {
            self.shared.queued_tasks.fetch_sub(1, Ordering::AcqRel);
            return Err(e);
        }

        Ok(handle)
    }

    /// Partitions `[0..total_items)` into `chunk_size` ranges and executes `body(start, end)`
    /// in parallel across worker threads, waiting for all chunks to complete.
    pub fn parallel_for<F>(&self, total_items: usize, chunk_size: usize, body: F) -> JxResult<()>
    where
        F: Fn(usize, usize) -> JxResult<()> + Send + Sync + 'static,
    {
        if total_items == 0 {
            return Ok(());
        }
        let step = chunk_size.max(1);
        let num_chunks = total_items.div_ceil(step);

        if num_chunks == 1 || self.num_workers() <= 1 {
            return body(0, total_items);
        }

        // Zero-allocation fork-join path when chunks <= num_workers and no other caller
        // currently owns the fork-join slot.
        if num_chunks <= self.num_workers() {
            if let Some(result) = self.try_fork_join(total_items, step, num_chunks, &body) {
                return result;
            }
        }

        /// RAII guard guaranteeing every already-submitted chunk is waited to completion
        /// before `parallel_for` returns (even on partial submit error or panic), preventing UAF
        /// in callers that partition borrowed slices across worker threads.
        struct JoinAllGuard {
            handles: Vec<TaskHandle>,
        }

        impl Drop for JoinAllGuard {
            fn drop(&mut self) {
                for h in &self.handles {
                    h.cancel();
                }
                for h in self.handles.drain(..) {
                    let _ = h.wait();
                }
            }
        }

        let shared_body = Arc::new(body);
        let mut guard = JoinAllGuard {
            handles: Vec::with_capacity(num_chunks.saturating_sub(1)),
        };
        let mut first_err: Option<JxError> = None;

        // Dispatch chunks 1..num_chunks to worker threads while the calling thread executes chunk 0
        // directly (saves 1 thread wakeup & context switch on every fork-join barrier!).
        for chunk_idx in 1..num_chunks {
            let start = chunk_idx * step;
            let end = (start + step).min(total_items);
            let f = Arc::clone(&shared_body);
            match self.submit("parallel_chunk", TaskPriority::Normal, None, move |token| {
                if token.is_cancelled() {
                    return Ok(());
                }
                f(start, end)
            }) {
                Ok(h) => guard.handles.push(h),
                Err(e) => {
                    first_err = Some(e);
                    for h in &guard.handles {
                        h.cancel();
                    }
                    break;
                }
            }
        }

        if first_err.is_none() {
            let end0 = step.min(total_items);
            if let Err(e) = shared_body(0, end0) {
                first_err = Some(e);
            }
        }

        for h in guard.handles.drain(..) {
            if let Err(e) = h.wait() {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }

        if let Some(err) = first_err {
            Err(err)
        } else {
            Ok(())
        }
    }

    /// Like [`parallel_for`](Self::parallel_for), but `grain` may be far smaller than
    /// `total_items / num_workers`: the calling thread and the workers claim one grain at a time,
    /// so a preempted or slower thread delays only the grain it holds instead of a fixed
    /// per-thread share of the range.
    pub fn parallel_for_dynamic<F>(&self, total_items: usize, grain: usize, body: F) -> JxResult<()>
    where
        F: Fn(usize, usize) -> JxResult<()> + Send + Sync + 'static,
    {
        if total_items == 0 {
            return Ok(());
        }
        let step = grain.max(1);
        let num_chunks = total_items.div_ceil(step);
        if num_chunks == 1 || self.num_workers() <= 1 {
            return body(0, total_items);
        }
        if num_chunks <= MAX_FORK_JOIN_CHUNKS {
            if let Some(result) = self.try_fork_join(total_items, step, num_chunks, &body) {
                return result;
            }
        }
        // Another caller owns the fork-join slot: fall back to at most one grain-aligned chunk
        // per worker so the task-queue path stays coarse.
        let coarse = step.saturating_mul(num_chunks.div_ceil(self.num_workers()));
        self.parallel_for(total_items, coarse, body)
    }

    /// Runs `num_chunks` ranges of `step` items through the fork-join slot, with the calling
    /// thread participating. Returns `None` when another caller currently owns the slot.
    fn try_fork_join<F>(
        &self,
        total_items: usize,
        step: usize,
        num_chunks: usize,
        body: &F,
    ) -> Option<JxResult<()>>
    where
        F: Fn(usize, usize) -> JxResult<()> + Sync,
    {
        // A poisoned lock only means an earlier `body` panicked on its calling thread; the join
        // guard had already drained that job, so the slot itself is still consistent.
        let _dispatch_guard = match self.shared.fork_join.dispatch_lock.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return None,
        };
        if self.shared.shutdown.load(Ordering::SeqCst) {
            return Some(Err(JxError::Device("executor is shutting down".into())));
        }
        fn trampoline<F: Fn(usize, usize) -> JxResult<()> + Sync>(
            ptr: *const (),
            start: usize,
            end: usize,
        ) -> JxResult<()> {
            // SAFETY: `ptr` points to the caller's `body`, which stays alive until
            // `ForkJoinJoinGuard::drop` has observed `pending == 0`.
            let f = unsafe { &*(ptr as *const F) };
            f(start, end)
        }

        /// Waits for every claimed chunk before the borrowed `body` can go out of scope, even
        /// when the calling thread unwinds.
        struct ForkJoinJoinGuard<'a> {
            fj: &'a ForkJoinSlot,
            spin_limit: u32,
        }
        impl Drop for ForkJoinJoinGuard<'_> {
            fn drop(&mut self) {
                // No-op unless the calling thread is unwinding out of its own chunk loop.
                self.fj.cancel_unclaimed();
                let t0 = Instant::now(); // TEMP-PROF
                let mut parked = false; // TEMP-PROF
                let mut spins = 0u32;
                while self.fj.pending.load(Ordering::Acquire) != 0 {
                    if spins < self.spin_limit {
                        spins += 1;
                        std::hint::spin_loop();
                    } else if let Ok(g) = self.fj.done_mu.lock() {
                        if self.fj.pending.load(Ordering::Acquire) != 0 {
                            parked = true; // TEMP-PROF
                            let _ = self.fj.done_cvar.wait_timeout(g, Duration::from_millis(1));
                        }
                    }
                }
                crate::TEMP_PROF_FJ[0].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed); // TEMP-PROF
                crate::TEMP_PROF_FJ[1].fetch_add(1, Ordering::Relaxed); // TEMP-PROF
                crate::TEMP_PROF_FJ[2].fetch_add(parked as u64, Ordering::Relaxed); // TEMP-PROF
            }
        }

        /// Marks the calling thread's current chunk finished, including on unwind.
        struct ChunkDoneGuard<'a>(&'a ForkJoinSlot);
        impl Drop for ChunkDoneGuard<'_> {
            fn drop(&mut self) {
                self.0.finish_chunk();
            }
        }

        let fj = &self.shared.fork_join;
        if let Ok(mut err_slot) = fj.first_err.lock() {
            *err_slot = None;
        }
        // The calling thread keeps spinning for stragglers as long as an idle worker would
        // before parking, so short imbalances never cost a sleep/wake round trip.
        let join_guard = ForkJoinJoinGuard {
            fj,
            spin_limit: self.shared.config.spin_iters().max(512),
        };
        fj.publish(ForkJoinPayload {
            total_items,
            step,
            num_chunks,
            fn_ptr: (body as *const F).cast::<()>(),
            trampoline: trampoline::<F>,
        });
        if fj.fj_sleepers.load(Ordering::SeqCst) > 0 {
            self.shared.priority_queue.notify_all();
        }

        let mut own_err: Option<JxError> = None;
        while let Some((_, start, end)) = fj.try_claim() {
            let _done = ChunkDoneGuard(fj);
            if let Err(e) = body(start, end) {
                own_err.get_or_insert(e);
            }
        }
        drop(join_guard);

        let worker_err = fj.first_err.lock().ok().and_then(|mut g| g.take());
        Some(match own_err.or(worker_err) {
            Some(e) => Err(e),
            None => Ok(()),
        })
    }

    pub fn create_command_queue(&self, executor: &Arc<Self>) -> CommandQueue {
        CommandQueue {
            executor: Arc::clone(executor),
            in_flight: Mutex::new(Vec::new()),
        }
    }

    pub fn metrics(&self) -> ExecutorMetrics {
        ExecutorMetrics {
            policy: self.shared.config.policy,
            num_workers: self.shared.config.num_workers,
            active_workers: self.shared.active_workers.load(Ordering::Relaxed),
            queue_depth: self.shared.queued_tasks.load(Ordering::Acquire),
            max_queue_depth: self.shared.priority_queue.max_depth(),
            completed_tasks: self.shared.completed_tasks.load(Ordering::Relaxed),
            failed_tasks: self.shared.failed_tasks.load(Ordering::Relaxed),
            cancelled_tasks: self.shared.cancelled_tasks.load(Ordering::Relaxed),
        }
    }

    pub fn shutdown(&self) {
        if self
            .shared
            .shutdown
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::Acquire)
            .is_ok()
        {
            // Wait for any active fork-join call to observe shutdown/finish before joining workers.
            let _fj_drain = self.shared.fork_join.dispatch_lock.lock();
            drop(_fj_drain);
            self.shared.priority_queue.notify_all();
            if let Ok(mut guard) = self.workers.lock() {
                for handle in guard.drain(..) {
                    let _ = handle.join();
                }
            }
        }
    }
}

impl Drop for ParallelExecutor {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Ordered command queue recording submitted tasks and synchronizing their completion.
pub struct CommandQueue {
    executor: Arc<ParallelExecutor>,
    in_flight: Mutex<Vec<TaskHandle>>,
}

impl CommandQueue {
    pub fn enqueue<F>(&self, name: impl Into<String>, job: F) -> JxResult<TaskHandle>
    where
        F: FnOnce(&CancellationToken) -> JxResult<()> + Send + 'static,
    {
        self.enqueue_with_priority(name, TaskPriority::Normal, None, job)
    }

    pub fn enqueue_with_priority<F>(
        &self,
        name: impl Into<String>,
        priority: TaskPriority,
        timeout: Option<Duration>,
        job: F,
    ) -> JxResult<TaskHandle>
    where
        F: FnOnce(&CancellationToken) -> JxResult<()> + Send + 'static,
    {
        let handle = self.executor.submit(name, priority, timeout, job)?;
        if let Ok(mut guard) = self.in_flight.lock() {
            guard.push(handle.clone());
        }
        Ok(handle)
    }

    /// Waits for all queued commands to finish and returns their execution receipts.
    pub fn synchronize(&self) -> JxResult<Vec<TaskReceipt>> {
        let handles: Vec<TaskHandle> = {
            let mut guard = self
                .in_flight
                .lock()
                .map_err(|_| JxError::Device("command queue lock poisoned".into()))?;
            std::mem::take(&mut *guard)
        };

        let mut receipts = Vec::with_capacity(handles.len());
        for handle in handles {
            receipts.push(handle.wait()?);
        }
        std::sync::atomic::fence(Ordering::SeqCst);
        Ok(receipts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn parallel_for_and_command_queue_synchronize() {
        let cfg = SchedulerConfig::for_workers(4, SchedulingPolicy::Balanced);
        let exec = Arc::new(ParallelExecutor::new(cfg));

        let sum = Arc::new(AtomicUsize::new(0));
        let sum_clone = Arc::clone(&sum);

        exec.parallel_for(1000, 128, move |start, end| {
            let local: usize = (start..end).sum();
            sum_clone.fetch_add(local, Ordering::Relaxed);
            Ok(())
        })
        .expect("parallel_for");

        let expected: usize = (0..1000).sum();
        assert_eq!(sum.load(Ordering::Relaxed), expected);

        let queue = exec.create_command_queue(&exec);
        let counter = Arc::new(AtomicUsize::new(0));
        for i in 0..8 {
            let c = Arc::clone(&counter);
            queue
                .enqueue(format!("job-{i}"), move |_| {
                    c.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                })
                .expect("enqueue");
        }
        let receipts = queue.synchronize().expect("synchronize");
        assert_eq!(receipts.len(), 8);
        assert_eq!(counter.load(Ordering::Relaxed), 8);
    }

    #[test]
    fn supports_task_cancellation_and_normal_backpressure() {
        let mut cfg = SchedulerConfig::for_workers(1, SchedulingPolicy::Balanced);
        cfg.max_queue_depth = 2;
        let exec = Arc::new(ParallelExecutor::new(cfg));

        let h = exec
            .submit("cancellable", TaskPriority::Low, None, |token| {
                token.cancel();
                Ok(())
            })
            .expect("submit");
        assert!(h.wait().is_err());
        assert_eq!(exec.metrics().cancelled_tasks, 1);

        // Hold the sole worker busy so the next Normal tasks remain queued and trigger real backpressure.
        let gate = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let running = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));

        let g1 = Arc::clone(&gate);
        let r1 = Arc::clone(&running);
        let blocker = exec
            .submit("blocker", TaskPriority::Normal, None, move |_| {
                {
                    let mut started = r1.0.lock().unwrap();
                    *started = true;
                    r1.1.notify_all();
                }
                let mut released = g1.0.lock().unwrap();
                while !*released {
                    released = g1.1.wait(released).unwrap();
                }
                Ok(())
            })
            .expect("blocker");

        {
            let mut started = running.0.lock().unwrap();
            while !*started {
                started = running.1.wait(started).unwrap();
            }
        }

        // Fill queue to max_queue_depth = 2 with Normal tasks.
        let q1 = exec
            .submit("q1", TaskPriority::Normal, None, |_| Ok(()))
            .expect("q1");
        let q2 = exec
            .submit("q2", TaskPriority::Normal, None, |_| Ok(()))
            .expect("q2");
        assert_eq!(exec.metrics().queue_depth, 2);

        // 3rd Normal task MUST fail with backpressure (JXV-H03).
        let overflow = exec.submit("overflow", TaskPriority::Normal, None, |_| Ok(()));
        assert!(matches!(overflow, Err(JxError::ResourceLimitExceeded(_))));

        // Release blocker and verify all queued tasks finish cleanly.
        {
            let mut released = gate.0.lock().unwrap();
            *released = true;
            gate.1.notify_all();
        }
        blocker.wait().expect("blocker done");
        q1.wait().expect("q1 done");
        q2.wait().expect("q2 done");
        assert_eq!(exec.metrics().queue_depth, 0);
    }

    #[test]
    fn parallel_for_joins_already_submitted_chunks_on_partial_submit_error() {
        // JXV-C02 regression: if submit fails mid-loop due to backpressure, already-running
        // chunks MUST finish before `parallel_for` returns Err (preventing raw-pointer UAF).
        let mut cfg = SchedulerConfig::for_workers(2, SchedulingPolicy::Balanced);
        cfg.max_queue_depth = 2;
        let exec = Arc::new(ParallelExecutor::new(cfg));

        let in_flight = Arc::new(AtomicUsize::new(0));
        let in_flight_clone = Arc::clone(&in_flight);

        let res = exec.parallel_for(20, 1, move |_, _| {
            in_flight_clone.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(15));
            in_flight_clone.fetch_sub(1, Ordering::SeqCst);
            Ok(())
        });

        assert!(
            res.is_err(),
            "expected backpressure error on 20 chunks with depth=2"
        );
        assert_eq!(
            in_flight.load(Ordering::SeqCst),
            0,
            "all launched chunks must complete before parallel_for returns"
        );
    }

    #[test]
    fn parallel_for_dynamic_runs_every_item_exactly_once() {
        // Many more grains than workers: each participant claims grains one at a time, and no
        // item may be skipped or run twice across repeated jobs on the same slot.
        let exec = ParallelExecutor::new(SchedulerConfig::for_workers(4, SchedulingPolicy::Balanced));
        const TOTAL: usize = 10_007;
        let hits: Arc<Vec<AtomicUsize>> = Arc::new((0..TOTAL).map(|_| AtomicUsize::new(0)).collect());
        for round in 1..=200usize {
            let h = Arc::clone(&hits);
            exec.parallel_for_dynamic(TOTAL, 13, move |start, end| {
                assert!(start < end && end <= TOTAL && end - start <= 13);
                for slot in &h[start..end] {
                    slot.fetch_add(1, Ordering::Relaxed);
                }
                Ok(())
            })
            .expect("parallel_for_dynamic");
            assert!(
                hits.iter().all(|c| c.load(Ordering::Relaxed) == round),
                "round {round}: an item was skipped or repeated"
            );
        }
    }

    #[test]
    fn parallel_for_dynamic_joins_all_grains_before_returning_an_error() {
        let exec = ParallelExecutor::new(SchedulerConfig::for_workers(4, SchedulingPolicy::Balanced));
        let in_flight = Arc::new(AtomicUsize::new(0));
        let ran = Arc::new(AtomicUsize::new(0));
        let (f, r) = (Arc::clone(&in_flight), Arc::clone(&ran));
        let res = exec.parallel_for_dynamic(64, 1, move |start, _| {
            f.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(Duration::from_micros(200));
            r.fetch_add(1, Ordering::SeqCst);
            f.fetch_sub(1, Ordering::SeqCst);
            if start == 17 {
                Err(JxError::Device("grain 17 failed".into()))
            } else {
                Ok(())
            }
        });
        assert!(matches!(res, Err(JxError::Device(msg)) if msg.contains("grain 17")));
        assert_eq!(in_flight.load(Ordering::SeqCst), 0);
        assert_eq!(ran.load(Ordering::SeqCst), 64);

        // The slot must be reusable after a failed job.
        let sum = Arc::new(AtomicUsize::new(0));
        let s = Arc::clone(&sum);
        exec.parallel_for_dynamic(1000, 7, move |start, end| {
            s.fetch_add(end - start, Ordering::Relaxed);
            Ok(())
        })
        .expect("slot reusable after error");
        assert_eq!(sum.load(Ordering::Relaxed), 1000);
    }

    #[test]
    fn parallel_for_dynamic_survives_a_panicking_grain_on_any_thread() {
        let exec = ParallelExecutor::new(SchedulerConfig::for_workers(4, SchedulingPolicy::Balanced));
        for _ in 0..20 {
            let in_flight = Arc::new(AtomicUsize::new(0));
            let f = Arc::clone(&in_flight);
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                exec.parallel_for_dynamic(256, 4, move |start, end| {
                    f.fetch_add(1, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_micros(50));
                    f.fetch_sub(1, Ordering::SeqCst);
                    if (start..end).contains(&40) {
                        panic!("grain 40 panicked");
                    }
                    Ok(())
                })
            }));
            // A panic on a worker surfaces as Err; a panic on the calling thread unwinds.
            assert!(!matches!(outcome, Ok(Ok(()))));
            assert_eq!(in_flight.load(Ordering::SeqCst), 0, "a grain outlived the call");
            let sum = Arc::new(AtomicUsize::new(0));
            let s = Arc::clone(&sum);
            exec.parallel_for_dynamic(500, 9, move |start, end| {
                s.fetch_add(end - start, Ordering::Relaxed);
                Ok(())
            })
            .expect("slot reusable after panic");
            assert_eq!(sum.load(Ordering::Relaxed), 500);
        }
    }

    #[test]
    fn fork_join_immediate_startup_has_no_generation_race() {
        // Regression test: dispatching `parallel_for` immediately after `ParallelExecutor::new()`
        // before OS worker threads enter their loops must never miss generation 1 or deadlock.
        for _ in 0..50 {
            let exec =
                ParallelExecutor::new(SchedulerConfig::for_workers(4, SchedulingPolicy::Balanced));
            let sum = Arc::new(AtomicUsize::new(0));
            let s = Arc::clone(&sum);
            exec.parallel_for(256, 64, move |start, end| {
                s.fetch_add(end - start, Ordering::Relaxed);
                Ok(())
            })
            .expect("immediate parallel_for must succeed");
            assert_eq!(sum.load(Ordering::Acquire), 256);
        }
    }
}
