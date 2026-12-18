//! Display-only Haas snapshots. The final pass uses the recorder's full audio.

use super::{StreamTextEvent, TranscriptionManager};
use crate::audio_toolkit::{audio::AudioFrameCallback, constants::WHISPER_SAMPLE_RATE};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;
use tauri::Manager;
use tauri_specta::Event;

const RATE: usize = WHISPER_SAMPLE_RATE as usize;
const FRAME: usize = RATE * 16 / 1000;
// Decode the first short prefix early, then advance by six 80 ms frames.
const FIRST: usize = RATE * 800 / 1000;
const UPDATE: usize = RATE * 480 / 1000;
const PAUSE: usize = RATE * 384 / 1000;
const LIMIT: usize = RATE * 4800 / 1000;

// The engine can discard stale work without taking the event delivery lock.
static GENERATION: AtomicU64 = AtomicU64::new(0);

// Only event delivery and recording changes need to exclude each other.
fn delivery_guard() -> std::sync::MutexGuard<'static, ()> {
    static DELIVERY: Mutex<()> = Mutex::new(());
    DELIVERY.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) struct PreviewWorker(u64);

impl PreviewWorker {
    fn begin() -> Self {
        let _guard = delivery_guard();
        Self(GENERATION.fetch_add(1, Ordering::AcqRel) + 1)
    }

    pub(crate) fn start(app: tauri::AppHandle) -> Option<(Self, AudioFrameCallback)> {
        let worker = Self::begin();
        let id = worker.0;
        let (feed, rx) = audio_feed();
        std::thread::Builder::new()
            .name("haas-preview".into())
            .spawn(move || {
                if GENERATION.load(Ordering::Acquire) != id {
                    return;
                }
                let manager = app.state::<Arc<TranscriptionManager>>();
                let mark = manager.engine.cancel_mark().for_preview(&GENERATION, id);
                // A missing voiceprint or failed load disables this preview.
                // Never retry a focused request without its voiceprint.
                let Ok(mut batch) = manager.batch_context() else {
                    return;
                };
                batch.run_options.streaming = true;
                run(
                    id,
                    rx,
                    |pcm| {
                        manager
                            .run_batch(mark, pcm, &batch.run_options, &batch.active_model)
                            .ok()
                            .map(|result| result.text)
                    },
                    |event| {
                        let _ = event.emit(&app);
                    },
                );
            })
            .ok()?;
        Some((worker, feed))
    }

    pub(crate) fn stop(self) {
        drop(self);
    }
}

impl Drop for PreviewWorker {
    fn drop(&mut self) {
        let _guard = delivery_guard();
        if GENERATION.load(Ordering::Acquire) == self.0 {
            GENERATION.store(self.0 + 1, Ordering::Release);
        }
    }
}

fn audio_feed() -> (AudioFrameCallback, mpsc::Receiver<Vec<f32>>) {
    let (tx, rx) = mpsc::sync_channel(LIMIT / FRAME);
    let feed = Arc::new(move |samples: &[f32]| {
        // VAD can release many pre-roll frames together. Bound the queue in
        // samples, not callback calls, and never wait on the recorder thread.
        for frame in samples.chunks(FRAME) {
            if tx.try_send(frame.to_vec()).is_err() {
                break;
            }
        }
    });
    (feed, rx)
}

#[derive(Default)]
struct Window {
    pcm: Vec<f32>,
    quiet: usize,
    decoded: usize,
}

impl Window {
    // A cut consumes each frame exactly once. Between cuts each request
    // replaces the whole tentative suffix, as Haas keeps no cross-call state.
    fn push(&mut self, frame: &[f32]) -> bool {
        let power = frame.iter().map(|x| x * x).sum::<f32>();
        if power < frame.len() as f32 * 1e-6 {
            if self.pcm.is_empty() {
                return false;
            }
            self.quiet += frame.len();
        } else {
            self.quiet = 0;
        }
        self.pcm.extend_from_slice(frame);
        self.quiet >= PAUSE || self.pcm.len() + FRAME > LIMIT
    }

    fn ready(&self) -> bool {
        self.pcm.len() >= FIRST && self.pcm.len() - self.decoded >= UPDATE
    }
}

fn run(
    id: u64,
    rx: mpsc::Receiver<Vec<f32>>,
    mut decode: impl FnMut(Vec<f32>) -> Option<String>,
    mut emit: impl FnMut(&StreamTextEvent),
) {
    let mut window = Window::default();
    let mut text = StreamTextEvent {
        committed: String::new(),
        tentative: String::new(),
    };
    while GENERATION.load(Ordering::Acquire) == id {
        let mut cut = match rx.recv_timeout(Duration::from_millis(320)) {
            Ok(frame) => window.push(&frame),
            // When capture VAD suppresses silence we get no more frames.
            Err(mpsc::RecvTimeoutError::Timeout) => true,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };
        // Catch up after a slow inference without queuing obsolete requests.
        while !cut {
            let Ok(frame) = rx.try_recv() else { break };
            cut = window.push(&frame);
        }
        if window.pcm.is_empty() || (!cut && !window.ready()) {
            continue;
        }
        if GENERATION.load(Ordering::Acquire) != id {
            break;
        }
        if window.decoded != window.pcm.len() {
            window.decoded = window.pcm.len();
            let Some(result) = decode(window.pcm.clone()) else {
                break;
            };
            text.tentative = result;
        }
        if cut {
            text.committed.push_str(&text.tentative);
            // Only the last three lines are visible. Bound IPC and layout
            // costs even when hands-free dictation runs for a long time.
            if let Some((last, _)) = text.committed.char_indices().rev().nth(255) {
                text.committed.drain(..last);
            }
            text.tentative.clear();
            window = Window::default();
        }
        let _guard = delivery_guard();
        if GENERATION.load(Ordering::Acquire) != id {
            break;
        }
        emit(&text);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_feed_is_bounded_even_with_large_preroll() {
        let (feed, rx) = audio_feed();
        feed(&vec![0.1; LIMIT * 2]);
        assert_eq!(rx.try_iter().map(|frame| frame.len()).sum::<usize>(), LIMIT);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "requires HANDY_TRANSCRIBE_WORKER_EXE, HANDY_TEST_MODEL, HANDY_TEST_WAV (4 s speech) and adjacent speaker.onnx"]
    fn focused_preview_updates_then_finalizes_with_the_same_worker() {
        use super::super::{
            run_options_with, AppSettings, Backend, DeviceSelector, EngineSupervisor, LoadSpec,
            VerifiedFileStamp,
        };
        use base64::{engine::general_purpose::STANDARD, Engine};
        use std::path::PathBuf;

        let path = PathBuf::from(std::env::var_os("HANDY_TEST_MODEL").unwrap());
        let wav = PathBuf::from(std::env::var_os("HANDY_TEST_WAV").unwrap());
        let audio = crate::audio_toolkit::read_wav_samples(wav).unwrap();
        let speaker = std::fs::read(path.with_file_name("speaker.onnx")).unwrap();
        let voice = crate::focus::extract_voiceprint(&speaker, &audio).unwrap();
        let settings = AppSettings {
            focus_enabled: true,
            native_filler_removal_enabled: true,
            ..Default::default()
        };
        let mut options = run_options_with(&settings, || Ok(STANDARD.encode(voice))).unwrap();
        let engine = EngineSupervisor::new(true);
        let stamp = VerifiedFileStamp::read(&path).unwrap();
        let spec = LoadSpec {
            path,
            backend: Backend::Auto,
            device: DeviceSelector::Auto,
        };
        engine.load_verified(spec, stamp).unwrap();
        let worker = PreviewWorker::begin();
        let (feed, rx) = audio_feed();
        let split = RATE * 2;
        assert!(
            audio[..split].chunks(FRAME).any(|frame| {
                frame.iter().map(|x| x * x).sum::<f32>() >= frame.len() as f32 * 1e-6
            }),
            "fixture must contain speech in the first two seconds"
        );
        feed(&audio[..split]);
        let mut remaining = Some(feed);
        let mut updates = Vec::new();
        options.streaming = true;
        let mark = engine.cancel_mark().for_preview(&GENERATION, worker.0);
        run(
            worker.0,
            rx,
            |pcm| {
                Some(
                    engine
                        .transcribe_since(mark, pcm, options.clone())
                        .unwrap()
                        .text,
                )
            },
            |event| {
                updates.push(format!("{}{}", event.committed, event.tentative));
                if let Some(feed) = remaining.take() {
                    feed(&audio[split..audio.len().min(LIMIT)]);
                }
            },
        );
        assert!(updates.len() >= 2 && updates.iter().any(|text| !text.is_empty()));
        options.streaming = false;
        assert!(!engine.transcribe(audio, options).unwrap().text.is_empty());
        engine.unload().wait();
    }

    #[test]
    fn cut_on_pause_or_limit_and_update_only_after_new_audio() {
        let mut window = Window::default();
        for _ in 0..FIRST / FRAME {
            assert!(!window.push(&[0.1; FRAME]));
        }
        assert!(window.ready());
        window.decoded = window.pcm.len();
        assert!(!window.ready());
        for _ in 1..PAUSE / FRAME {
            assert!(!window.push(&[0.; FRAME]));
        }
        assert!(window.push(&[0.; FRAME]));
        let mut continuous = Window::default();
        for _ in 1..LIMIT / FRAME {
            assert!(!continuous.push(&[0.1; FRAME]));
        }
        assert!(continuous.push(&[0.1; FRAME]));
        assert_eq!(continuous.pcm.len(), LIMIT);
    }

    #[test]
    fn stop_during_inference_suppresses_late_text_and_preserves_next_take() {
        let worker = PreviewWorker::begin();
        let (feed, rx) = audio_feed();
        feed(&vec![0.1; FIRST]);
        let mut worker = Some(worker);
        let mut next = None;
        run(
            worker.as_ref().unwrap().0,
            rx,
            |_| {
                worker.take().unwrap().stop();
                next = Some(PreviewWorker::begin());
                Some("old".into())
            },
            |_| panic!("stale event"),
        );
        let next = next.unwrap();
        let (feed, rx) = audio_feed();
        feed(&vec![0.1; FIRST]);
        let mut feed = Some(feed);
        let mut updates = Vec::new();
        run(
            next.0,
            rx,
            |pcm| {
                if let Some(feed) = feed.take() {
                    // Audio arriving during a run is coalesced into one
                    // replacement. Commit that replacement once at the pause.
                    feed(&vec![0.1; UPDATE * 2]);
                    feed(&vec![0.; PAUSE]);
                    Some("part".into())
                } else {
                    assert_eq!(pcm.len(), FIRST + UPDATE * 2 + PAUSE);
                    Some("whole".into())
                }
            },
            |event| updates.push((event.committed.clone(), event.tentative.clone())),
        );
        assert_eq!(
            updates,
            [("".into(), "part".into()), ("whole".into(), "".into())]
        );
    }
}
