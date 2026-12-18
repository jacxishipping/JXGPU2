//! Diagnostic fork-join dispatch benchmark: measures per-call `parallel_for`
//! latency for trivial and short bodies so barrier overhead can be separated
//! from real kernel work. Run with:
//! `cargo test -p jxvgpu-scheduler --release --test forkjoin_bench -- --ignored --nocapture`

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use jxvgpu_scheduler::{ParallelExecutor, SchedulerConfig, SchedulingPolicy};

#[test]
#[ignore]
fn measure_parallel_for_dispatch_overhead() {
    for workers in [4usize, 8] {
        let exec = ParallelExecutor::new(SchedulerConfig::for_workers(
            workers,
            SchedulingPolicy::Balanced,
        ));
        let counter = AtomicUsize::new(0);

        // No-op body: pure fork-join dispatch/join cost while workers stay hot.
        let iters = 20_000;
        for _ in 0..200 {
            exec.parallel_for(workers, 1, |_, _| Ok(())).unwrap();
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            exec.parallel_for(workers, 1, |_, _| Ok(())).unwrap();
        }
        let noop_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        // No-op with a serial gap between calls: forces workers to park, so this
        // measures wake-up latency instead of a hot spin path.
        let gap = std::time::Duration::from_micros(100);
        let gap_iters = 2_000;
        let t1 = Instant::now();
        for _ in 0..gap_iters {
            std::thread::sleep(gap);
            exec.parallel_for(workers, 1, |_, _| Ok(())).unwrap();
        }
        let parked_us = t1.elapsed().as_secs_f64() * 1e6 / gap_iters as f64 - 100.0;

        counter.fetch_add(1, Ordering::Relaxed);
        println!(
            "workers={workers}: hot noop = {noop_us:.2} us/call; parked noop = {parked_us:.2} us/call (gap subtracted)"
        );
    }
}
