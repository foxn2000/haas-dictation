//! The worker process: the only place speech.cpp native code runs. Owns
//! the model, and serves [`Request`]s until the parent
//! closes its stdin.
//!
//! A dedicated thread reads stdin so the parent's writes never block, and
//! EOF closes the queue; the owner drops the model before exiting. The parent
//! kills a hung worker after its shutdown grace period.

use super::protocol::{
    read_message, write_message, Backend, Capabilities, DeviceInfo, DeviceSelector, LoadedInfo,
    Request, Response, Transcript,
};
use super::{CPU_ONLY_FLAG, LOG_LEVEL_ENV};
use log::{debug, error, warn, LevelFilter, Log, Metadata, Record};
use speech_cpp::{Model, TranscribeOptions};
use std::fs::File;
use std::io::{self, BufReader, Write};
use std::path::Path;
use std::sync::mpsc;
use std::thread;

/// Prefix on worker log lines so the parent can tell them apart from raw
/// native output (e.g. a `GGML_ASSERT` message right before an abort).
pub(super) const LOG_LINE_PREFIX: &str = "\u{1}";

/// A request as handed from the stdin reader to the main loop.
struct Incoming {
    request: Request,
    pcm: Vec<f32>,
}

pub fn run() -> i32 {
    // The worker owns the per-run engine scratch, so it needs the same glibc
    // tuning as the app (#1792). Before anything allocates.
    crate::memory::init_allocator();
    #[cfg(unix)]
    ignore_app_signals();
    #[cfg(target_os = "linux")]
    set_process_name();
    // Take the real stdout for the protocol before any native code runs, and
    // point fd 1 at stderr: ggml writes to stdout in places, and any stray
    // byte there would corrupt the protocol stream.
    let protocol_out = match take_stdout_for_protocol() {
        Ok(file) => file,
        Err(e) => {
            eprintln!("transcribe worker: failed to claim stdout: {e}");
            return 2;
        }
    };
    init_logger();

    // Initialize before spawning threads: first device enumeration mutates
    // ggml's process environment.
    let cpu_only = std::env::args_os().any(|arg| arg == CPU_ONLY_FLAG);
    inject_fault("init", !cpu_only);
    speech_cpp::set_log_handler(|level, message| match level {
        speech_cpp::Level::Debug => debug!("{}", message.trim_end()),
        speech_cpp::Level::Info => log::info!("{}", message.trim_end()),
        speech_cpp::Level::Warn => warn!("{}", message.trim_end()),
        speech_cpp::Level::Error => error!("{}", message.trim_end()),
    });
    debug!("speech.cpp {}", speech_cpp::version());
    // speech.cpp enumerates devices even for a CPU load. Do this here, while
    // single threaded, and only expose CPU entries from a CPU-only worker.
    let mut devices = speech_cpp::devices();
    if cpu_only {
        devices.retain(|d| d.kind == speech_cpp::DeviceKind::Cpu);
    }
    let (requests_tx, requests) = mpsc::channel();
    if let Err(e) = thread::Builder::new()
        .name("transcribe-worker-in".into())
        .spawn(move || read_requests(requests_tx))
    {
        error!("Failed to start the request reader: {}", e);
        return 2;
    }

    let mut output = protocol_out;
    let mut session: Option<(Model, LoadedInfo)> = None;

    while let Ok(Incoming { request, pcm }) = requests.recv() {
        let finished_run = matches!(request, Request::Run { .. });
        let response = match request {
            Request::Hello { list_devices } => Response::Hello {
                devices: list_devices.then(|| {
                    inject_fault("list", !cpu_only);
                    devices.iter().map(DeviceInfo::from_device).collect()
                }),
            },
            Request::Load {
                path,
                backend,
                device,
            } => {
                // Free any previous model first to avoid holding two at once.
                session = None;
                match load(&path, backend, device, cpu_only, &devices) {
                    Ok(loaded) => {
                        let info = loaded.1.clone();
                        session = Some(loaded);
                        Response::Loaded(info)
                    }
                    Err(e) => Response::Error(e),
                }
            }
            Request::Run { options } => match session.as_mut() {
                Some((session, info)) => {
                    inject_fault("run", info.on_gpu);
                    match session.transcribe(
                        &pcm,
                        16_000,
                        &TranscribeOptions {
                            streaming: options.streaming,
                            transcript_mode: options.transcript_mode,
                            voiceprint: options.voiceprint,
                            keywords: options.keywords,
                            keywords_alpha: options.keywords_alpha,
                            keywords_guard: None,
                        },
                    ) {
                        Ok(text) => Response::Transcript(Transcript { text }),
                        Err(e) => Response::Error(e.to_string()),
                    }
                }
                None => not_loaded(),
            },
        };
        if let Err(e) = write_message(&mut output, &response, None) {
            error!("Protocol write failed: {}", e);
            return 1;
        }
        // After the reply, so it never delays the transcript.
        if finished_run {
            drop(pcm);
            crate::memory::trim_freed_memory();
        }
    }
    // Metal requires every model to be freed before static teardown.
    drop(session);
    0
}

/// The reader only owns the channel. EOF lets the main loop finish and free
/// its model; cancellation and hangs are bounded by the parent process.
fn read_requests(requests: mpsc::Sender<Incoming>) {
    let mut input = BufReader::new(io::stdin().lock());
    loop {
        match read_message::<Request>(&mut input) {
            Ok(Some((request, pcm))) => {
                if requests.send(Incoming { request, pcm }).is_err() {
                    return;
                }
            }
            Ok(None) => return,
            Err(e) => {
                error!("Protocol read failed: {}", e);
                return;
            }
        }
    }
}

fn not_loaded() -> Response {
    Response::Error("no model loaded".to_string())
}

fn load(
    path: &Path,
    backend: Backend,
    selector: DeviceSelector,
    cpu_only: bool,
    devices: &[speech_cpp::DeviceInfo],
) -> Result<(Model, LoadedInfo), String> {
    let device = if cpu_only || backend == Backend::Cpu {
        "cpu".to_string()
    } else {
        match selector {
            DeviceSelector::Auto => "auto".to_string(),
            DeviceSelector::Key(key) => devices
                .iter()
                .find(|d| {
                    let info = DeviceInfo::from_device(d);
                    info.is_gpu() && (info.key == key || d.name == key)
                })
                .map(|d| d.name.clone())
                .unwrap_or_else(|| {
                    warn!(
                        "Stored speech GPU device '{}' is unavailable; using auto",
                        key
                    );
                    "auto".to_string()
                }),
            DeviceSelector::Index(index) => devices
                .iter()
                .find(|d| d.index == index)
                .map(|d| d.name.clone())
                .ok_or_else(|| {
                    format!("No compute device with index {index} (see --list-devices)")
                })?,
        }
    };
    inject_fault("load", !device.eq_ignore_ascii_case("cpu"));
    let model = Model::load(path, &device).map_err(|e| format!("Failed to load model: {e}"))?;
    let bound = model.device();
    let on_gpu = !bound.eq_ignore_ascii_case("cpu");
    let info = LoadedInfo {
        arch: "fastconformer".into(),
        variant: model.name(),
        backend: if on_gpu { "metal" } else { "cpu" }.into(),
        device: bound,
        on_gpu,
        capabilities: Capabilities {
            supports_streaming: true,
            supports_translate: false,
            supports_language_detect: false,
            languages: vec!["ja".into()],
        },
        supports_initial_prompt: false,
        supports_long_form: false,
        supports_vocabulary: true,
    };
    Ok((model, info))
}

/// Debug-build fault injection for exercising crash/hang recovery:
/// `HANDY_WORKER_FAULT=<abort|segv|hang>@<init|list|load|run>`
/// (`abort` is what `GGML_ASSERT` ends in, `segv` a real invalid memory write)
/// (`init` is backend registration, before the hello). With `HANDY_WORKER_FAULT_ONCE=<marker
/// path>` it fires only in the first worker to reach that stage (the marker
/// file records that it fired). With `HANDY_WORKER_FAULT_GPU_ONLY=1` it fires
/// only on a GPU (backend init and device listing count as GPU work unless
/// the worker is CPU-only), so recovery on CPU can succeed.
#[cfg(debug_assertions)]
fn inject_fault(stage: &str, on_gpu: bool) {
    let Ok(spec) = std::env::var("HANDY_WORKER_FAULT") else {
        return;
    };
    let Some((kind, at)) = spec.split_once('@') else {
        return;
    };
    if at != stage {
        return;
    }
    if !on_gpu && std::env::var_os("HANDY_WORKER_FAULT_GPU_ONLY").is_some() {
        return;
    }
    if let Some(marker) = std::env::var_os("HANDY_WORKER_FAULT_ONCE") {
        if std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&marker)
            .is_err()
        {
            return;
        }
    }
    eprintln!("injected fault: {kind} at {stage}");
    match kind {
        "abort" => std::process::abort(),
        // SAFETY: deliberately crash the worker with a real invalid memory
        // write, as a faulting driver does: SIGSEGV on Unix, an access
        // violation on Windows (where raising SIGSEGV only exits with code
        // 3). On Unix, restore the default disposition first so Rust's
        // stack-overflow handler doesn't get involved.
        "segv" => unsafe {
            #[cfg(unix)]
            libc::signal(libc::SIGSEGV, libc::SIG_DFL);
            std::ptr::write_volatile(std::ptr::null_mut::<u32>(), 1);
        },
        "hang" => loop {
            std::thread::sleep(std::time::Duration::from_secs(3600));
        },
        _ => {}
    }
}

#[cfg(not(debug_assertions))]
fn inject_fault(_stage: &str, _on_gpu: bool) {}

/// Logs go to stderr as `\x01LEVEL\ttarget\tmessage` lines; the parent
/// re-logs them at the same level.
struct StderrLogger;

impl Log for StderrLogger {
    fn enabled(&self, metadata: &Metadata) -> bool {
        metadata.level() <= log::max_level()
    }

    fn log(&self, record: &Record) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let message = record.args().to_string();
        let mut stderr = io::stderr().lock();
        for line in message.lines() {
            let _ = writeln!(
                stderr,
                "{LOG_LINE_PREFIX}{}\t{}\t{}",
                record.level(),
                record.target(),
                line
            );
        }
    }

    fn flush(&self) {
        let _ = io::stderr().flush();
    }
}

fn init_logger() {
    static LOGGER: StderrLogger = StderrLogger;
    let level = std::env::var(LOG_LEVEL_ENV)
        .ok()
        .and_then(|v| v.parse::<LevelFilter>().ok())
        .unwrap_or(LevelFilter::Info);
    if log::set_logger(&LOGGER).is_ok() {
        log::set_max_level(level);
    }
}

/// SIGUSR2 toggles transcription in the app (and WebKitGTK uses SIGUSR1).
/// Aimed at Handy by name, e.g. the README's `pkill -USR2 -n handy`, one
/// can reach this worker instead, and its default action would kill it.
#[cfg(unix)]
fn ignore_app_signals() {
    // SAFETY: setting a signal's disposition to SIG_IGN has no preconditions.
    unsafe {
        libc::signal(libc::SIGUSR1, libc::SIG_IGN);
        libc::signal(libc::SIGUSR2, libc::SIG_IGN);
    }
}

/// Started from /proc/self/exe, the kernel names this process "exe". Name it
/// as Handy's, but not `handy`: `pkill`/`killall` match names case-sensitively,
/// so `pkill -USR2 -n handy` keeps reaching the app, never this newer process.
#[cfg(target_os = "linux")]
fn set_process_name() {
    // SAFETY: PR_SET_NAME copies a NUL-terminated name of up to 16 bytes.
    unsafe {
        libc::prctl(libc::PR_SET_NAME, c"Handy-worker".as_ptr());
    }
}

#[cfg(unix)]
fn take_stdout_for_protocol() -> io::Result<File> {
    use std::os::fd::FromRawFd;
    // SAFETY: plain fd duplication; the new fd is owned by the returned File.
    unsafe {
        let fd = libc::dup(libc::STDOUT_FILENO);
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        if libc::dup2(libc::STDERR_FILENO, libc::STDOUT_FILENO) < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(File::from_raw_fd(fd))
    }
}

#[cfg(windows)]
fn take_stdout_for_protocol() -> io::Result<File> {
    use std::os::windows::io::FromRawHandle;
    // Native code writes through the CRT's fd 1, so redirect that one. The
    // protocol uses the OS handle behind a CRT duplicate of the original.
    // SAFETY: CRT fd duplication; the duplicate's handle is owned by the File
    // for the rest of the process.
    unsafe {
        let fd = libc::dup(1);
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        if libc::dup2(2, 1) < 0 {
            return Err(io::Error::last_os_error());
        }
        let handle = libc::get_osfhandle(fd);
        if handle == -1 {
            return Err(io::Error::last_os_error());
        }
        Ok(File::from_raw_handle(handle as _))
    }
}
