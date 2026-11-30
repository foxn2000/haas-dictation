//! Reference-only Japanese live text, independent of the final local ASR result.
//!
//! SpeechAnalyzer needs macOS 26 on Apple Silicon. It performs on-device
//! recognition without SFSpeechRecognizer authorization or a speech usage key:
//! <https://developer.apple.com/documentation/speech/asking-permission-to-use-speech-recognition>.
//! The recorder must still obtain microphone permission before capturing audio.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod platform {
    use std::ffi::{c_char, c_void, CStr};
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::ptr::NonNull;
    use std::sync::Arc;

    type OnText = dyn Fn(&str, &str) + Send + Sync + 'static;

    extern "C" {
        fn handy_live_transcriber_start(
            callback: extern "C" fn(*mut c_void, *const c_char, *const c_char),
            context: *mut c_void,
        ) -> *mut c_void;
        fn handy_live_transcriber_push(
            handle: *mut c_void,
            samples: *const f32,
            count: i32,
            sample_rate: i32,
        );
        fn handy_live_transcriber_stop(handle: *mut c_void);
    }

    extern "C" fn on_text(
        context: *mut c_void,
        committed: *const c_char,
        tentative: *const c_char,
    ) {
        // Swift holds its callback gate throughout invocation. Clone before
        // calling user code so even a reentrant drop keeps the closure alive.
        let callback = unsafe { (&*context.cast::<Arc<OnText>>()).clone() };
        let committed = unsafe { CStr::from_ptr(committed) }.to_string_lossy();
        let tentative = unsafe { CStr::from_ptr(tentative) }.to_string_lossy();
        // Unwinding across the Swift/C boundary would abort the process.
        if catch_unwind(AssertUnwindSafe(|| callback(&committed, &tentative))).is_err() {
            log::error!("Apple Speech live preview callback panicked");
        }
    }

    /// An on-device Japanese preview session. Callbacks run on a Swift worker;
    /// keep them short. Start and stop may block and belong off the audio thread.
    pub struct LivePreview {
        handle: NonNull<c_void>,
        // Box gives Swift a stable, thin pointer to the callback's Arc.
        _callback: Box<Arc<OnText>>,
    }

    // Swift confines conversion to a serial queue and serializes callbacks.
    // This type deliberately is not Sync; ownership prevents push/stop races.
    unsafe impl Send for LivePreview {}

    impl LivePreview {
        /// Start a preview, or return None if unavailable. Missing Japanese
        /// assets are installed in the background; a later start can succeed.
        pub fn start(
            on_text_callback: impl Fn(&str, &str) + Send + Sync + 'static,
        ) -> Option<Self> {
            let mut callback: Box<Arc<OnText>> = Box::new(Arc::new(on_text_callback));
            let context = (&mut *callback as *mut Arc<OnText>).cast();
            let handle = NonNull::new(unsafe { handy_live_transcriber_start(on_text, context) })?;
            Some(Self {
                handle,
                _callback: callback,
            })
        }

        /// Copy and enqueue mono 16 kHz f32 audio without waiting for recognition.
        pub fn push(&self, samples: &[f32]) {
            // Each FFI count is a C int. Typical recorder buffers are ~100 ms.
            for chunk in samples.chunks(i32::MAX as usize) {
                unsafe {
                    handy_live_transcriber_push(
                        self.handle.as_ptr(),
                        chunk.as_ptr(),
                        chunk.len() as i32,
                        16_000,
                    );
                }
            }
        }

        /// Finish input and allow up to 1.5 seconds for final results. Waits for
        /// an in-flight callback; no callbacks occur after this method returns.
        pub fn stop(self) {
            drop(self);
        }
    }

    impl Drop for LivePreview {
        fn drop(&mut self) {
            // Swift disables and drains its callback gate before returning.
            // Only then may Rust automatically drop the callback box.
            unsafe { handy_live_transcriber_stop(self.handle.as_ptr()) };
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use platform::LivePreview;

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
pub struct LivePreview;

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
impl LivePreview {
    pub fn start(_: impl Fn(&str, &str) + Send + Sync + 'static) -> Option<Self> {
        None
    }

    pub fn push(&self, _: &[f32]) {}

    pub fn stop(self) {}
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod tests {
    use super::LivePreview;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    #[test]
    #[ignore = "requires the real Apple Speech service and installed ja_JP assets"]
    fn apple_speech_japanese_preview_and_repeated_start_stop() {
        // A 16 kHz mono PCM16 WAV of Japanese speech containing "音声入力".
        let Ok(path) = std::env::var("HAAS_TEST_WAV") else {
            eprintln!("HAAS_TEST_WAV is not set; skipping");
            return;
        };
        let mut reader = hound::WavReader::open(path).expect("open Japanese test audio");
        let spec = reader.spec();
        assert_eq!(spec.sample_rate, 16_000);
        assert_eq!(spec.channels, 1);
        assert_eq!(spec.bits_per_sample, 16);
        assert_eq!(spec.sample_format, hound::SampleFormat::Int);
        let samples: Vec<f32> = reader
            .samples::<i16>()
            .map(|sample| f32::from(sample.expect("read PCM16 sample")) / 32768.0)
            .collect();

        for run in 1..=3 {
            let started = Instant::now();
            let last = Arc::new(Mutex::new((String::new(), String::new(), 0usize)));
            let observed = Arc::clone(&last);
            let preview = LivePreview::start(move |committed, tentative| {
                println!(
                    "run {run} [{:8.3}s] committed={committed:?} tentative={tentative:?}",
                    started.elapsed().as_secs_f64()
                );
                let mut last = observed.lock().expect("lock callback text");
                *last = (committed.into(), tentative.into(), last.2 + 1);
            })
            .expect(
                "Apple Speech start failed; see Swift errors above (service/assets unavailable)",
            );
            for chunk in samples.chunks(1600) {
                preview.push(chunk);
                std::thread::sleep(Duration::from_millis(100));
            }
            let stopping = Instant::now();
            // Exercise explicit stop and Drop on successive sessions.
            if run == 2 {
                drop(preview);
            } else {
                preview.stop();
            }
            println!("run {run} stop took {:?}", stopping.elapsed());
            let (committed, tentative, calls) = last.lock().expect("lock final text").clone();
            std::thread::sleep(Duration::from_millis(100));
            assert_eq!(last.lock().expect("lock stopped text").2, calls);
            assert!(
                format!("{committed}{tentative}").contains("音声入力"),
                "run {run}: expected 音声入力 in {committed:?} + {tentative:?}"
            );
            // No Swift task should retain the Rust callback after stopping.
            assert_eq!(Arc::strong_count(&last), 1);
        }
    }
}

/// A bounded, non-blocking recorder feed. Swift work and teardown stay on this
/// worker; a slow preview may drop display-only frames without stalling capture.
pub(crate) struct PreviewWorker {
    tx: std::sync::mpsc::SyncSender<Option<Vec<f32>>>,
    active: std::sync::Arc<std::sync::atomic::AtomicBool>,
    thread: std::thread::JoinHandle<()>,
}
impl PreviewWorker {
    pub fn start(
        app: tauri::AppHandle,
    ) -> Option<(Self, crate::audio_toolkit::audio::AudioFrameCallback)> {
        use crate::managers::transcription::StreamTextEvent;
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            mpsc, Arc,
        };
        use tauri_specta::Event;
        let (tx, rx) = mpsc::sync_channel::<Option<Vec<f32>>>(64);
        let active = Arc::new(AtomicBool::new(true));
        let gate = active.clone();
        let thread = std::thread::Builder::new()
            .name("apple-preview".into())
            .spawn(move || {
                let preview = LivePreview::start(move |committed, tentative| {
                    if gate.load(Ordering::Acquire) {
                        let _ = StreamTextEvent {
                            committed: committed.into(),
                            tentative: tentative.into(),
                        }
                        .emit(&app);
                    }
                });
                while let Ok(Some(samples)) = rx.recv() {
                    if let Some(preview) = &preview {
                        preview.push(&samples);
                    }
                }
                if let Some(preview) = preview {
                    preview.stop();
                }
            })
            .map_err(|e| log::warn!("Cannot start live preview worker: {e}"))
            .ok()?;
        let feed = tx.clone();
        let on_audio = Arc::new(move |samples: &[f32]| {
            let _ = feed.try_send(Some(samples.to_vec()));
        });
        Some((Self { tx, active, thread }, on_audio))
    }
    pub fn stop(self) {
        self.active
            .store(false, std::sync::atomic::Ordering::Release);
        let _ = self.tx.send(None);
        if self.thread.join().is_err() {
            log::warn!("Apple preview worker panicked");
        }
    }
}
