//! Process isolation for speech.cpp.
//!
//! All speech.cpp native code (backend init, device enumeration, model
//! load, inference) runs in a child process: the Handy executable
//! re-launched with [`WORKER_FLAG`]. A GPU driver fault, `GGML_ASSERT` abort,
//! or hang then kills only the worker.
//!
//! [`EngineSupervisor`] is the single owner of that worker. It loads and
//! unloads models, runs batch transcriptions, cancels them, and
//! recovers from crashes and hangs (retrying in a CPU-only worker when the
//! GPU was at fault), so the rest of the app never sees processes, restarts
//! or fallback. At most one worker holds a model at a time, and it lives
//! exactly as long as that model, so unloading returns all of its CPU and GPU
//! memory to the OS. Listing compute devices may briefly run a second,
//! model-less worker.
//!
//! A CPU-only worker selects speech.cpp's `cpu` device directly, so it never
//! creates a Metal context. Native model ownership stays on the worker's main
//! thread, which drops the model before a normal process exit.
//!
//! - `protocol`: the framed request/response protocol between the two.
//! - `supervisor`: the parent side ([`EngineSupervisor`]).
//! - `worker`: the child process.

mod protocol;
mod supervisor;
mod worker;

pub use protocol::{Backend, DeviceInfo, DeviceSelector, LoadedInfo, RunOptions, Transcript};
pub use supervisor::{CancelMark, EngineError, EngineSupervisor, LoadSpec, Unloading};

/// Hidden first argument that turns the executable into a worker.
pub const WORKER_FLAG: &str = "--transcribe-worker";
/// Worker argument: select only the CPU device.
const CPU_ONLY_FLAG: &str = "--cpu-only";
const LOG_LEVEL_ENV: &str = "HANDY_TRANSCRIBE_WORKER_LOG";

/// Whether this process was launched as a transcription worker. Checked in
/// `main` before CLI parsing, Tauri, or single-instance handling.
pub fn is_worker_invocation() -> bool {
    std::env::args_os()
        .nth(1)
        .is_some_and(|arg| arg == WORKER_FLAG)
}

/// Run the worker until the parent closes its stdin. Returns the exit code.
pub fn run_worker() -> i32 {
    worker::run()
}
