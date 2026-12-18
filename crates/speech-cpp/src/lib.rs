//! Whole-buffer speech recognition through speech.cpp's C API, major version 4.
//!
//! Initialize devices (with `devices` or `Model::load`) during single-threaded startup.
//! ggml's first Metal device enumeration mutates the process environment, so it must
//! not overlap another thread reading the environment.

mod ffi;

use std::ffi::{c_char, c_uint, c_void, CStr, CString};
use std::fmt;
use std::path::Path;
use std::ptr;
use std::sync::{Once, RwLock};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Severity of a speech.cpp or ggml log message.
pub enum Level {
    Debug,
    Info,
    Warn,
    Error,
}

type LogHandler = fn(Level, &str);
static LOG_HANDLER: RwLock<Option<LogHandler>> = RwLock::new(None);
static LOG_INIT: Once = Once::new();

/// Sets the process-wide handler. It may be called concurrently from any library thread.
/// Handler panics are caught before returning to C; handlers must not reenter the same model.
pub fn set_log_handler(f: fn(Level, &str)) {
    *LOG_HANDLER.write().unwrap_or_else(|e| e.into_inner()) = Some(f);
    LOG_INIT.call_once(|| unsafe { ffi::speech_log_set(Some(log_callback), ptr::null_mut()) });
}

unsafe extern "C" fn log_callback(level: c_uint, text: *const c_char, _: *mut c_void) {
    let _ = std::panic::catch_unwind(|| {
        let handler = *LOG_HANDLER.read().unwrap_or_else(|e| e.into_inner());
        if let Some(handler) = handler {
            let level = match level {
                0 => Level::Debug,
                1 => Level::Info,
                2 => Level::Warn,
                _ => Level::Error,
            };
            handler(level, &copy_string(text));
        }
    });
}

// All callers copy borrowed C strings while their owner is still alive.
unsafe fn copy_string(value: *const c_char) -> String {
    if value.is_null() {
        String::new()
    } else {
        CStr::from_ptr(value).to_string_lossy().into_owned()
    }
}

/// Returns the speech.cpp release, rather than the C API version.
pub fn version() -> String {
    unsafe { copy_string(ffi::speech_version()) }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Whether a device uses CPU, dedicated GPU, or shared GPU memory.
pub enum DeviceKind {
    Cpu,
    Gpu,
    IntegratedGpu,
}

#[derive(Debug, Clone)]
/// An enumerated device; memory is in bytes (zero when unavailable).
pub struct DeviceInfo {
    pub index: usize,
    pub name: String,
    pub description: String,
    pub kind: DeviceKind,
    pub memory_total: u64,
}

/// Lists devices. See the crate-level startup requirement before the first call.
pub fn devices() -> Vec<DeviceInfo> {
    unsafe {
        (0..ffi::speech_device_count())
            .filter_map(|index| {
                let mut kind = 0;
                let mut memory_total = 0;
                let mut memory_free = 0;
                if ffi::speech_device_get_kind(index, &mut kind) != ffi::OK {
                    return None;
                }
                if ffi::speech_device_memory(index, &mut memory_total, &mut memory_free) != ffi::OK
                {
                    memory_total = 0;
                }
                Some(DeviceInfo {
                    index,
                    name: copy_string(ffi::speech_device_name(index)),
                    description: copy_string(ffi::speech_device_description(index)),
                    kind: match kind {
                        1 => DeviceKind::Gpu,
                        2 => DeviceKind::IntegratedGpu,
                        _ => DeviceKind::Cpu,
                    },
                    memory_total,
                })
            })
            .collect()
    }
}

#[derive(Debug, Clone)]
/// An owned copy of a speech.cpp status and its thread-local diagnostics.
pub struct Error {
    pub status: i32,
    pub message: String,
    pub option: Option<String>,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(option) = &self.option {
            write!(f, "{option}: ")?;
        }
        write!(f, "{} (status {})", self.message, self.status)
    }
}
impl std::error::Error for Error {}

fn check(status: i32) -> Result<(), Error> {
    if status == ffi::OK {
        return Ok(());
    }
    // Copy each thread-local diagnostic before making another library call, including free.
    unsafe {
        let message = copy_string(ffi::speech_last_error());
        let option = ffi::speech_last_error_option();
        Err(Error {
            status,
            message: if message.is_empty() {
                format!("speech.cpp returned status {status}")
            } else {
                message
            },
            option: if option.is_null() {
                None
            } else {
                Some(copy_string(option))
            },
        })
    }
}

fn invalid(message: &str, option: &str) -> Error {
    Error {
        status: ffi::INVALID_ARGUMENT,
        message: message.into(),
        option: Some(option.into()),
    }
}

fn c_string(value: &str, option: &str) -> Result<CString, Error> {
    CString::new(value).map_err(|_| invalid("value contains a NUL byte", option))
}

fn voiceprint_string(value: Option<&str>) -> Result<CString, Error> {
    // Only None may disable conditioning. Reject malformed base64 here because
    // the native decoder includes the offending character in its diagnostics.
    let Some(value) = value else {
        return Ok(CString::default());
    };
    const ENCODED_LEN: usize = 192 * size_of::<f32>() / 3 * 4;
    if value.len() != ENCODED_LEN
        || !value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/'))
    {
        return Err(invalid("invalid Haas voiceprint", "voiceprint"));
    }
    c_string(value, "voiceprint")
}

struct LoadParams(*mut ffi::LoadParams);
impl Drop for LoadParams {
    fn drop(&mut self) {
        unsafe { ffi::speech_load_params_free(self.0) }
    }
}
struct ModelInfo(*mut ffi::ModelInfo);
impl Drop for ModelInfo {
    fn drop(&mut self) {
        unsafe { ffi::speech_model_info_free(self.0) }
    }
}
struct Request<'a> {
    raw: *mut ffi::Request,
    _model: &'a Model,
}
impl Drop for Request<'_> {
    fn drop(&mut self) {
        unsafe { ffi::speech_request_free(self.raw) }
    }
}

/// A loaded model. Concurrent transcriptions serialize inside speech.cpp.
/// Drop every model before process exit, as required by ggml's Metal backend.
pub struct Model {
    raw: *mut ffi::Model,
    device: String,
    name: String,
}

// speech.h permits concurrent model access and serializes requests internally.
// Requests borrow the model and cannot escape transcribe, so Drop cannot race a request.
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { ffi::speech_model_free(self.raw) }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TranscriptMode {
    #[default]
    Verbatim,
    Intended,
}

#[derive(Clone, Default)]
/// Per-request Haas v1.5 recognition settings.
pub struct TranscribeOptions {
    /// Use Haas streaming windows within this request. Each request starts fresh.
    pub streaming: bool,
    pub transcript_mode: TranscriptMode,
    /// Standard base64 of 192 little-endian unit-vector float32s. None follows all speakers.
    pub voiceprint: Option<String>,
    /// Newline-separated entries such as `Anthropic=アンソロピック`.
    pub keywords: Option<String>,
    /// Positive boost strength; requires keywords.
    pub keywords_alpha: Option<f32>,
    /// Keeps only boosted edits containing a whole keyword; requires keywords.
    pub keywords_guard: Option<bool>,
}

impl fmt::Debug for TranscribeOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TranscribeOptions")
            .field("streaming", &self.streaming)
            .field("transcript_mode", &self.transcript_mode)
            .field("has_voiceprint", &self.voiceprint.is_some())
            .field("has_keywords", &self.keywords.is_some())
            .field("keywords_alpha", &self.keywords_alpha)
            .field("keywords_guard", &self.keywords_guard)
            .finish()
    }
}

impl Model {
    /// Loads on `auto`, `cpu`, `gpu`, or an enumerated name such as `MTL0`.
    /// See the crate-level startup requirement before loading the first model.
    pub fn load(path: &Path, device: &str) -> Result<Self, Error> {
        let path = path
            .to_str()
            .ok_or_else(|| invalid("model path must be UTF-8", "model_path"))?;
        let path = c_string(path, "model_path")?;
        let device = c_string(device, "device")?;
        unsafe {
            let mut params = LoadParams(ptr::null_mut());
            check(ffi::speech_load_params_new(&mut params.0))?;
            check(ffi::speech_load_params_set_device(
                params.0,
                device.as_ptr(),
            ))?;
            let mut model = Self {
                raw: ptr::null_mut(),
                device: String::new(),
                name: String::new(),
            };
            check(ffi::speech_model_load(
                path.as_ptr(),
                params.0,
                &mut model.raw,
            ))?;
            let mut info = ModelInfo(ptr::null_mut());
            check(ffi::speech_model_get_info(model.raw, &mut info.0))?;
            model.device = copy_string(ffi::speech_model_info_device(info.0));
            model.name = copy_string(ffi::speech_model_info_name(info.0));
            Ok(model)
        }
    }

    /// Returns the actual selected device, such as `MTL0` or `CPU`.
    pub fn device(&self) -> String {
        self.device.clone()
    }
    /// Returns the model's name from its GGUF metadata.
    pub fn name(&self) -> String {
        self.name.clone()
    }

    /// Recognizes mono float samples, nominally in [-1, 1], resampling if needed.
    /// The audio and options are copied; the request is freed before this returns.
    pub fn transcribe(
        &self,
        samples: &[f32],
        sample_rate: u32,
        opts: &TranscribeOptions,
    ) -> Result<String, Error> {
        let sample_rate = i32::try_from(sample_rate)
            .map_err(|_| invalid("sample rate exceeds C int range", "audio"))?;
        unsafe {
            let mut request = Request {
                raw: ptr::null_mut(),
                _model: self,
            };
            check(ffi::speech_request_new(self.raw, &mut request.raw))?;
            check(ffi::speech_request_set_audio(
                request.raw,
                samples.as_ptr(),
                samples.len(),
                sample_rate,
            ))?;
            check(ffi::speech_request_set_bool(
                request.raw,
                ffi::STREAMING,
                i32::from(opts.streaming),
            ))?;
            if opts.streaming {
                // Six 80 ms encoder frames per preview update. Keep Haas's
                // default eight-frame lookahead for the overlapping windows.
                check(ffi::speech_request_set_int(request.raw, ffi::CHUNK_LEN, 6))?;
            }
            let mode = match opts.transcript_mode {
                TranscriptMode::Verbatim => c"verbatim",
                TranscriptMode::Intended => c"intended",
            };
            check(ffi::speech_request_set_string(
                request.raw,
                ffi::TRANSCRIPT_MODE,
                mode.as_ptr(),
            ))?;
            let voiceprint = voiceprint_string(opts.voiceprint.as_deref())?;
            check(ffi::speech_request_set_string(
                request.raw,
                ffi::VOICEPRINT,
                voiceprint.as_ptr(),
            ))?;
            if let Some(keywords) = &opts.keywords {
                let keywords = c_string(keywords, "keywords")?;
                check(ffi::speech_request_set_string(
                    request.raw,
                    ffi::KEYWORDS,
                    keywords.as_ptr(),
                ))?;
            }
            if let Some(alpha) = opts.keywords_alpha {
                check(ffi::speech_request_set_float(
                    request.raw,
                    ffi::KEYWORDS_ALPHA,
                    f64::from(alpha),
                ))?;
            }
            if let Some(guard) = opts.keywords_guard {
                check(ffi::speech_request_set_bool(
                    request.raw,
                    ffi::KEYWORDS_GUARD,
                    i32::from(guard),
                ))?;
            }
            check(ffi::speech_transcribe(request.raw))?;
            let result = ffi::speech_request_result(request.raw);
            let text = if result.is_null() {
                ptr::null()
            } else {
                ffi::speech_result_text(result)
            };
            if text.is_null() {
                return Err(Error {
                    status: ffi::INTERNAL,
                    message: "recognition returned no text result".into(),
                    option: None,
                });
            }
            Ok(copy_string(text))
        }
    }
}
