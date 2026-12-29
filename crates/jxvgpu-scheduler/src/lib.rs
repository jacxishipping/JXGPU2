pub mod affinity;
pub mod executor;
pub mod policy;
pub mod task;
pub mod work_queue;
pub mod work_stealing;
pub mod worker;

pub use affinity::pin_current_thread_to_core;
pub use executor::{CommandQueue, ExecutorMetrics, ParallelExecutor};
pub use policy::{SchedulerConfig, SchedulingPolicy};
pub use task::{CancellationToken, TaskHandle, TaskId, TaskPriority, TaskReceipt, TaskStatus};
pub use work_queue::PriorityWorkQueue;
pub use work_stealing::WorkStealingRing;

pub static TEMP_PROF_FJ: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3]; // TEMP-PROF
