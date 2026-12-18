use crate::audio_feedback::{play_feedback_sound, play_feedback_sound_blocking, SoundType};
use crate::audio_toolkit::VadPolicy;
use crate::managers::audio::{recording_notice_code, AudioRecordingManager, RecordingSource};
use crate::managers::history::HistoryManager;
use crate::managers::model::ModelManager;
use crate::managers::transcription::{Transcription, TranscriptionManager};
use crate::notices::{self, Notice, NoticeCode, NoticeSource};
use crate::settings::{get_settings, AppSettings, RewriteMode, RewriteProfile, VocabularyEntry};
use crate::shortcut;
use crate::tray::{set_tray_state, TrayIconState};
use crate::utils::{
    self, show_processing_overlay, show_recording_overlay, show_transcribing_overlay,
};
use crate::TranscriptionCoordinator;
use log::{debug, error, warn};
use once_cell::sync::Lazy;
use serde::{Deserialize, Serialize};
use specta::Type;
use std::collections::HashMap;
use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
#[cfg(target_os = "macos")]
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Manager};
use tauri_specta::Event;

/// How a dictation ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Type)]
#[serde(rename_all = "lowercase")]
pub enum TranscriptionOutcome {
    /// The text was typed.
    Typed,
    /// Nothing was heard, so nothing was typed.
    Empty,
    /// The microphone sent only digital silence (e.g. muted).
    Silent,
    /// Transcribing or pasting failed.
    Failed,
}

/// Emitted when a dictation finishes (not on cancel); onboarding uses it to measure speed.
#[derive(Clone, Debug, Serialize, Deserialize, Type, tauri_specta::Event)]
pub struct TranscriptionCompleteEvent {
    pub outcome: TranscriptionOutcome,
    pub audio_seconds: f64,
    pub wait_seconds: f64,
}

fn emit_transcription_complete(
    app: &AppHandle,
    outcome: TranscriptionOutcome,
    sample_count: usize,
    stop_time: Instant,
) {
    let event = TranscriptionCompleteEvent {
        outcome,
        audio_seconds: sample_count as f64
            / crate::audio_toolkit::constants::WHISPER_SAMPLE_RATE as f64,
        wait_seconds: stop_time.elapsed().as_secs_f64(),
    };
    if let Err(e) = event.emit(app) {
        warn!("Failed to emit transcription complete: {e}");
    }
}

/// Nothing to type: `Silent` if the microphone sent only zeros, else `Empty`.
fn empty_outcome(input_silent: bool) -> TranscriptionOutcome {
    if input_silent {
        TranscriptionOutcome::Silent
    } else {
        TranscriptionOutcome::Empty
    }
}

const CANCELLATION_POLL_INTERVAL: Duration = Duration::from_millis(25);

/// Bumped per recording session, so a late paste from an earlier session
/// doesn't reset the tray or hide the overlay of a newer one.
static RECORDING_SESSION: AtomicU64 = AtomicU64::new(0);

// Only the coordinator starts and stops takes. The stop action moves the PID
// into the transcription task so later takes cannot change its paste target.
#[cfg(target_os = "macos")]
static RECORDING_FRONTMOST_PID: Mutex<Option<i32>> = Mutex::new(None);

/// Drop guard that finishes the transcription pipeline, including immediate
/// model unloading on early exits.
struct FinishGuard(AppHandle, Arc<TranscriptionManager>);
impl Drop for FinishGuard {
    fn drop(&mut self) {
        self.1.maybe_unload_immediately("transcription session");
        if let Some(c) = self.0.try_state::<TranscriptionCoordinator>() {
            c.notify_processing_finished();
        }
        // The pipeline just freed its large transient buffers (captured PCM,
        // WAV copy, engine scratch); hand the cached pages back to the OS so
        // they don't sit in malloc arenas until they get swapped out (#1792).
        crate::memory::trim_freed_memory();
    }
}

/// A WAV belongs to retention only after its history row is committed.
pub(crate) struct PendingRecording {
    path: std::path::PathBuf,
    retained: bool,
}

impl PendingRecording {
    pub(crate) fn save(path: std::path::PathBuf, samples: &[f32]) -> anyhow::Result<Self> {
        let pending = Self {
            path,
            retained: false,
        };
        crate::audio_toolkit::save_wav_file(&pending.path, samples)?;
        crate::audio_toolkit::verify_wav_file(&pending.path, samples.len())?;
        Ok(pending)
    }

    pub(crate) fn retain_if(&mut self, retained: bool) {
        self.retained = retained;
    }
}

impl Drop for PendingRecording {
    fn drop(&mut self) {
        if !self.retained {
            if let Err(e) = std::fs::remove_file(&self.path) {
                if e.kind() != std::io::ErrorKind::NotFound {
                    warn!("Could not remove uncommitted recording: {e}");
                }
            }
        }
    }
}

// Shortcut Action Trait
pub trait ShortcutAction: Send + Sync {
    fn start(&self, app: &AppHandle, binding_id: &str, shortcut_str: &str);
    fn stop(&self, app: &AppHandle, binding_id: &str, shortcut_str: &str);
}

// Transcribe Action
struct TranscribeAction;

/// Field name for structured output JSON schema
const TRANSCRIPTION_FIELD: &str = "transcription";

/// Strip invisible Unicode characters that some LLMs may insert
fn strip_invisible_chars(s: &str) -> String {
    s.replace(['\u{200B}', '\u{200C}', '\u{200D}', '\u{FEFF}'], "")
}

/// Bound and sanitize untrusted rewrites before either history or paste uses them.
/// This constrains hidden instructions and runaway replies, not semantic fidelity.
fn sanitize_post_processed_text(output: &str, input: &str) -> Option<String> {
    let mut clean = String::new();
    let mut chars = output.chars().peekable();
    while let Some(c) = chars.next() {
        // ANSI CSI and control strings (OSC, DCS, SOS, PM, APC), including C1 forms.
        let escape = if c == '\u{1b}' { chars.next() } else { None };
        if escape == Some('[') || c == '\u{9b}' {
            for c in chars.by_ref() {
                if ('\u{40}'..='\u{7e}').contains(&c) {
                    break;
                }
            }
            continue;
        }
        if matches!(escape, Some(']' | 'P' | 'X' | '^' | '_'))
            || matches!(c, '\u{90}' | '\u{98}' | '\u{9d}'..='\u{9f}')
        {
            while let Some(c) = chars.next() {
                if c == '\u{7}' || c == '\u{9c}' {
                    break;
                }
                if c == '\u{1b}' && chars.peek() == Some(&'\\') {
                    chars.next();
                    break;
                }
            }
            continue;
        }
        if c == '\u{1b}' {
            // Other ANSI escapes have optional intermediate bytes then a final byte.
            if escape.is_some_and(|c| (' '..='/').contains(&c)) {
                for c in chars.by_ref() {
                    if !(' '..='/').contains(&c) {
                        break;
                    }
                }
            }
            continue;
        }
        if (c.is_control() && c != '\n' && c != '\t')
            || matches!(c, '\u{ad}' | '\u{34f}' | '\u{61c}' | '\u{115f}'..='\u{1160}'
                | '\u{17b4}'..='\u{17b5}' | '\u{180b}'..='\u{180f}'
                | '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}'
                | '\u{2060}'..='\u{206f}' | '\u{3164}' | '\u{feff}' | '\u{ffa0}'
                | '\u{e0000}'..='\u{e0fff}')
        {
            continue;
        }
        clean.push(c);
    }
    let clean = clean.trim_end_matches('\n');
    let limit = input.chars().count().saturating_mul(3).saturating_add(200);
    (!clean.trim().is_empty() && clean.chars().count() <= limit).then(|| clean.to_string())
}

/// Strip a leading `<think>...</think>` block. Some endpoints can't disable
/// reasoning, and some local servers put the reasoning text into `content`
/// instead of a separate field — without this the user would get the model's
/// chain of thought pasted along with the cleaned transcription.
fn strip_think_block(s: &str) -> &str {
    if let Some(rest) = s.trim_start().strip_prefix("<think>") {
        if let Some(end) = rest.find("</think>") {
            return rest[end + "</think>".len()..].trim_start();
        }
    }
    s
}

fn render_rewrite_prompt(
    template: &str,
    transcription: &str,
    vocabulary: &[VocabularyEntry],
) -> String {
    static PLACEHOLDER: Lazy<regex::Regex> =
        Lazy::new(|| regex::Regex::new(r"\$\{(?:output|vocabulary)\}").unwrap());
    let words = if vocabulary.is_empty() {
        "(なし)".to_string()
    } else {
        vocabulary
            .iter()
            .map(|entry| entry.written.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    };
    PLACEHOLDER
        .replace_all(template, |captures: &regex::Captures<'_>| {
            if &captures[0] == "${output}" {
                transcription
            } else {
                words.as_str()
            }
        })
        .into_owned()
}

/// Returns `true` when a transcription has no meaningful content to
/// post-process (empty or whitespace-only). Used to skip the post-processing
/// LLM call when nothing was actually transcribed, which would otherwise make
/// the model reply with an error message such as "you need to provide the
/// transcription".
fn is_blank_transcription(transcription: &str) -> bool {
    transcription.trim().is_empty()
}

fn non_blank_post_processed_text(text: String) -> Option<String> {
    if is_blank_transcription(&text) {
        warn!(
            "Post-processing returned an empty response. Falling back to original transcription."
        );
        None
    } else {
        Some(text)
    }
}

async fn complete_unless_cancelled<F, C>(operation: F, is_cancelled: C) -> Option<F::Output>
where
    F: Future,
    C: Fn() -> bool,
{
    tokio::pin!(operation);

    loop {
        if is_cancelled() {
            return None;
        }

        if let Ok(result) =
            tokio::time::timeout(CANCELLATION_POLL_INTERVAL, operation.as_mut()).await
        {
            return Some(result);
        }
    }
}

/// What became of a transcription's post-processing.
#[derive(Debug, PartialEq, Eq)]
enum PostProcessOutcome {
    /// There was no speech to process.
    Skipped,
    Done(String),
    /// The user asked for it, but it couldn't run or produced nothing, so the
    /// transcript goes out as it is.
    Failed,
}

async fn post_process_transcription(
    settings: &AppSettings,
    profile: &RewriteProfile,
    transcription: &str,
) -> PostProcessOutcome {
    if is_blank_transcription(transcription) {
        debug!("Post-processing skipped because the transcription is empty");
        return PostProcessOutcome::Skipped;
    }
    if profile.prompt.trim().is_empty() {
        debug!("Post-processing skipped because the profile prompt is empty");
        return PostProcessOutcome::Failed;
    }

    let provider = settings.post_process_provider(&profile.provider_id);
    if provider.is_some_and(|provider| provider.supports_structured_output) {
        let system_prompt = render_rewrite_prompt(&profile.prompt, "", &settings.custom_vocabulary);
        let json_schema = serde_json::json!({
            "type": "object",
            "properties": {
                (TRANSCRIPTION_FIELD): {
                    "type": "string",
                    "description": "The cleaned and processed transcription text"
                }
            },
            "required": [TRANSCRIPTION_FIELD],
            "additionalProperties": false
        });

        match crate::llm_client::send_rewrite_profile_completion(
            settings,
            profile,
            transcription.to_string(),
            Some(system_prompt.trim().to_string()),
            Some(json_schema),
        )
        .await
        {
            Ok(Some(content)) => {
                let json = serde_json::from_str::<serde_json::Value>(strip_think_block(&content));
                let text = json
                    .as_ref()
                    .ok()
                    .and_then(|value| value.get(TRANSCRIPTION_FIELD))
                    .and_then(|value| value.as_str());
                return match text {
                    Some(text) => PostProcessOutcome::Done(strip_invisible_chars(text)),
                    None => {
                        error!("Structured output response has no valid 'transcription' field");
                        PostProcessOutcome::Failed
                    }
                };
            }
            Ok(None) => {
                error!("LLM API response has no content");
                return PostProcessOutcome::Failed;
            }
            Err(e) => {
                warn!("Structured output request failed: {e}. Retrying with plain text.");
            }
        }
    }

    let prompt = render_rewrite_prompt(&profile.prompt, transcription, &settings.custom_vocabulary);
    match crate::llm_client::send_rewrite_profile_completion(settings, profile, prompt, None, None)
        .await
    {
        Ok(Some(content)) => {
            PostProcessOutcome::Done(strip_invisible_chars(strip_think_block(&content)))
        }
        Ok(None) => {
            error!("LLM API response has no content");
            PostProcessOutcome::Failed
        }
        Err(e) => {
            error!("LLM post-processing failed: {e}. Falling back to original transcription.");
            PostProcessOutcome::Failed
        }
    }
}

pub(crate) struct ProcessedTranscription {
    pub final_text: String,
    pub post_processed_text: Option<String>,
    pub post_process_prompt: Option<String>,
    /// `final_text` is the bare transcript because post-processing failed.
    pub post_process_failed: bool,
}

/// History stores whether rewriting was requested. A retry uses the current
/// mode if that entry was recorded with rewriting enabled.
pub(crate) async fn process_transcription_output(
    app: &AppHandle,
    transcription: &str,
    post_process_requested: bool,
) -> ProcessedTranscription {
    let settings = get_settings(app);
    let mode = if post_process_requested {
        settings.rewrite_mode
    } else {
        RewriteMode::Off
    };
    process_transcription_with_mode(&settings, transcription, mode).await
}

pub(crate) async fn process_transcription_with_mode(
    settings: &AppSettings,
    transcription: &str,
    mode: RewriteMode,
) -> ProcessedTranscription {
    let mut final_text = transcription.to_string();
    let mut post_processed_text = None;
    let mut post_process_prompt = None;
    let mut post_process_failed = false;

    if let Some(profile) = settings.rewrite_profiles.for_mode(mode) {
        // A reply that's blank once cleaned is no better than none.
        let outcome = match post_process_transcription(settings, profile, transcription).await {
            PostProcessOutcome::Done(text) => sanitize_post_processed_text(&text, transcription)
                .and_then(non_blank_post_processed_text)
                .map_or(PostProcessOutcome::Failed, PostProcessOutcome::Done),
            outcome => outcome,
        };
        match outcome {
            PostProcessOutcome::Skipped => {}
            PostProcessOutcome::Failed => post_process_failed = true,
            PostProcessOutcome::Done(processed_text) => {
                final_text = processed_text.clone();
                post_processed_text = Some(processed_text);
                post_process_prompt = Some(profile.prompt.clone());
            }
        }
    }

    ProcessedTranscription {
        final_text,
        post_processed_text,
        post_process_prompt,
        post_process_failed,
    }
}

impl ShortcutAction for TranscribeAction {
    fn start(&self, app: &AppHandle, binding_id: &str, _shortcut_str: &str) {
        let start_time = Instant::now();
        debug!("TranscribeAction::start called for binding: {}", binding_id);

        // Load model in the background
        let tm = app.state::<Arc<TranscriptionManager>>();
        let rm = app.state::<Arc<AudioRecordingManager>>();

        // Load ASR model and VAD model in parallel
        let kickoff_started = Instant::now();
        let load_started = tm.initiate_model_load(true);
        let rm_clone = Arc::clone(&rm);
        std::thread::spawn(move || {
            if let Err(e) = rm_clone.preload_vad() {
                debug!("VAD pre-load failed: {}", e);
            }
        });
        let kickoff_elapsed = kickoff_started.elapsed();

        // Don't open the mic if nothing can transcribe the recording. A load
        // started above reports its own failure; one already running doesn't.
        if !tm.is_model_loaded() {
            let selected_model = get_settings(app).selected_model;
            if let Err(e) = app
                .state::<Arc<ModelManager>>()
                .get_model_path(&selected_model)
            {
                warn!("Not starting recording: no model can transcribe it ({})", e);
                if !load_started {
                    tm.raise_model_load_failed(&selected_model, &e);
                }
                return;
            }
        }

        let binding_id = binding_id.to_string();
        RECORDING_SESSION.fetch_add(1, Ordering::SeqCst);
        #[cfg(target_os = "macos")]
        {
            *RECORDING_FRONTMOST_PID
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = utils::frontmost_application_pid();
        }
        let tray_started = Instant::now();
        set_tray_state(app, TrayIconState::Recording);
        let tray_elapsed = tray_started.elapsed();

        // Get the microphone mode to determine audio feedback timing
        let plan_started = Instant::now();
        let settings = get_settings(app);
        let is_always_on = settings.always_on_microphone;

        let vad_policy = if settings.vad_enabled {
            VadPolicy::Offline
        } else {
            VadPolicy::Disabled
        };
        let plan_elapsed = plan_started.elapsed();

        let overlay_started = Instant::now();
        show_recording_overlay(app, binding_id == "hands_free");
        // Everything above runs before capture can begin, so each span here is
        // added keypress->capture latency.
        debug!(
            "start-path pre-recording steps: model_kickoff={:?} tray={:?} settings+stream_plan={:?} overlay={:?}",
            kickoff_elapsed,
            tray_elapsed,
            plan_elapsed,
            overlay_started.elapsed()
        );
        debug!("Microphone mode - always_on: {}", is_always_on);

        let mut recording_error: Option<anyhow::Error> = None;
        let recording_start_time = Instant::now();
        match rm.try_start_recording(binding_id, vad_policy) {
            Ok(readiness) => {
                debug!(
                    "Recording request accepted in {:?}; waiting for first microphone samples",
                    recording_start_time.elapsed()
                );
                let generation = readiness.generation();
                let app_clone = app.clone();
                let rm_clone = Arc::clone(&rm);
                std::thread::spawn(move || {
                    if !readiness.wait() {
                        debug!("Microphone readiness wait ended without receiving samples");
                        return;
                    }

                    // Development-only preview hook for evaluating the brief
                    // arming animation on hardware that normally starts too fast
                    // to make it visible.
                    #[cfg(debug_assertions)]
                    if let Ok(delay_ms) = std::env::var("HANDY_DEBUG_MIC_READY_DELAY_MS")
                        .unwrap_or_default()
                        .parse::<u64>()
                    {
                        let delay_ms = delay_ms.min(10_000);
                        if delay_ms > 0 {
                            debug!("Delaying microphone-ready cue by {delay_ms}ms for UI preview");
                            std::thread::sleep(Duration::from_millis(delay_ms));
                        }
                    }

                    if !rm_clone.is_recording_readiness_current(generation) {
                        debug!("Microphone became ready for an inactive recording");
                        return;
                    }

                    debug!("Microphone is receiving samples; recording is ready");

                    // The start chime is a readiness cue, so it must follow the
                    // first real input callback rather than Stream::play() or a
                    // fixed delay. The helper returns immediately when feedback
                    // is disabled; mute still follows the same readiness point.
                    if rm_clone.is_recording_readiness_current(generation) {
                        play_feedback_sound_blocking(&app_clone, SoundType::Start);
                    }
                    if rm_clone.is_recording_readiness_current(generation) {
                        rm_clone.apply_mute();
                    }
                });
            }
            Err(e) => {
                debug!("Failed to start recording: {}", e);
                recording_error = Some(e);
            }
        }

        if recording_error.is_none() {
            // Dynamically register the cancel shortcut in a separate task to avoid deadlock
            shortcut::register_cancel_shortcut(app);
        } else {
            // Starting failed (for example due to blocked microphone permissions).
            // Revert UI state so we don't stay stuck in the recording overlay.
            set_tray_state(app, TrayIconState::Idle);
            if let Some(err) = recording_error {
                notices::raise(
                    app,
                    Notice::new(recording_notice_code(&err), NoticeSource::Dictation)
                        .with_detail(format!("{err:#}")),
                );
            }
        }

        debug!(
            "TranscribeAction::start completed in {:?}",
            start_time.elapsed()
        );
    }

    fn stop(&self, app: &AppHandle, binding_id: &str, _shortcut_str: &str) {
        // Prevent a slow microphone from emitting a ready event or start chime
        // after the user has already requested stop.
        app.state::<Arc<AudioRecordingManager>>()
            .invalidate_recording_readiness();

        // Unregister the cancel shortcut when transcription stops
        shortcut::unregister_cancel_shortcut(app);

        let stop_time = Instant::now();
        debug!("TranscribeAction::stop called for binding: {}", binding_id);

        let ah = app.clone();
        let rm = Arc::clone(&app.state::<Arc<AudioRecordingManager>>());
        let tm = Arc::clone(&app.state::<Arc<TranscriptionManager>>());
        let hm = Arc::clone(&app.state::<Arc<HistoryManager>>());

        set_tray_state(app, TrayIconState::Transcribing);
        show_transcribing_overlay(app);

        // Unmute before playing audio feedback so the stop sound is audible
        rm.remove_mute();

        // Play audio feedback for recording stop
        play_feedback_sound(app, SoundType::Stop);

        let binding_id = binding_id.to_string(); // Clone binding_id for the async task
        let rewrite_mode = get_settings(app).rewrite_mode;
        let post_process = rewrite_mode != RewriteMode::Off;
        let cancel_generation = rm.cancel_generation();
        #[cfg(target_os = "macos")]
        let recording_frontmost_pid = RECORDING_FRONTMOST_PID
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();

        tauri::async_runtime::spawn(async move {
            let _guard = FinishGuard(ah.clone(), Arc::clone(&tm));
            debug!(
                "Starting async transcription task for binding: {}",
                binding_id
            );

            let stop_recording_time = Instant::now();
            if let Some(samples) =
                rm.stop_recording(RecordingSource::Dictation(binding_id), cancel_generation)
            {
                // Read now: by the time transcribing ends, another take may
                // have replaced it.
                let input_silent = rm.last_input_silent();
                debug!(
                    "Recording stopped and samples retrieved in {:?}, sample count: {}",
                    stop_recording_time.elapsed(),
                    samples.len()
                );

                if rm.was_cancelled_since(cancel_generation) {
                    debug!("Transcription operation cancelled after recording stop");
                    utils::hide_recording_overlay(&ah);
                    set_tray_state(&ah, TrayIconState::Idle);
                    return;
                }

                if samples.is_empty() {
                    debug!("Recording produced no audio samples; skipping persistence");
                    utils::hide_recording_overlay(&ah);
                    set_tray_state(&ah, TrayIconState::Idle);
                    emit_transcription_complete(&ah, empty_outcome(input_silent), 0, stop_time);
                } else {
                    // Save WAV concurrently with transcription
                    let sample_count = samples.len();
                    let file_name = format!(
                        "handy-{}.wav",
                        chrono::Utc::now().timestamp_nanos_opt().unwrap_or_default()
                    );
                    let wav_path = hm.recordings_dir().join(&file_name);
                    let retain = get_settings(&ah).recording_retention_period
                        != crate::settings::RecordingRetentionPeriod::Never;
                    let samples_for_wav = retain.then(|| samples.clone());
                    let wav_handle = tauri::async_runtime::spawn_blocking(
                        move || -> anyhow::Result<Option<PendingRecording>> {
                            let Some(samples) = samples_for_wav else {
                                return Ok(None);
                            };
                            PendingRecording::save(wav_path, &samples).map(Some)
                        },
                    );

                    // Recognize the whole recording concurrently with WAV save.
                    let transcription_time = Instant::now();
                    let transcription_result = tm.transcribe_recording(samples);
                    let mut pending_recording = match wav_handle.await {
                        Ok(Ok(pending)) => pending,
                        Ok(Err(e)) => {
                            error!("Failed to save/verify WAV: {e}");
                            None
                        }
                        Err(e) => {
                            error!("WAV save task panicked: {e}");
                            None
                        }
                    };
                    let wav_saved = pending_recording.is_some();

                    if rm.was_cancelled_since(cancel_generation) {
                        debug!("Transcription operation cancelled before output handling");
                        utils::hide_recording_overlay(&ah);
                        set_tray_state(&ah, TrayIconState::Idle);
                        return;
                    }

                    match transcription_result {
                        Ok(Transcription {
                            text: transcription,
                            language,
                        }) => {
                            debug!(
                                "Transcription completed in {:?}",
                                transcription_time.elapsed()
                            );

                            if post_process {
                                show_processing_overlay(&ah);
                            }
                            let Some(processed) = complete_unless_cancelled(
                                async {
                                    let settings = get_settings(&ah);
                                    process_transcription_with_mode(
                                        &settings,
                                        &transcription,
                                        rewrite_mode,
                                    )
                                    .await
                                },
                                || rm.was_cancelled_since(cancel_generation),
                            )
                            .await
                            else {
                                debug!("Transcription operation cancelled during output handling");
                                utils::hide_recording_overlay(&ah);
                                set_tray_state(&ah, TrayIconState::Idle);
                                return;
                            };

                            if rm.was_cancelled_since(cancel_generation) {
                                debug!("Transcription operation cancelled before paste");
                                utils::hide_recording_overlay(&ah);
                                set_tray_state(&ah, TrayIconState::Idle);
                                return;
                            }

                            // Save to history if WAV was saved
                            if wav_saved {
                                match hm.save_entry(
                                    file_name,
                                    transcription,
                                    post_process,
                                    processed.post_processed_text.clone(),
                                    processed.post_process_prompt.clone(),
                                    language,
                                ) {
                                    Ok(retained) => {
                                        if let Some(pending) = &mut pending_recording {
                                            pending.retain_if(retained);
                                        }
                                    }
                                    Err(err) => error!("Failed to save history entry: {}", err),
                                }
                            }

                            let final_text = processed.final_text;
                            if final_text.is_empty() {
                                utils::hide_recording_overlay(&ah);
                                set_tray_state(&ah, TrayIconState::Idle);
                                emit_transcription_complete(
                                    &ah,
                                    empty_outcome(input_silent),
                                    sample_count,
                                    stop_time,
                                );
                            } else {
                                let ah_clone = ah.clone();
                                let paste_time = Instant::now();
                                let post_process_failed = processed.post_process_failed;
                                let rm_for_paste = Arc::clone(&rm);
                                // Taken before the paste thread exists, and so
                                // before the next session can start.
                                let session = RECORDING_SESSION.load(Ordering::SeqCst);
                                // Off the main thread: paste sleeps between steps, and a
                                // paste into Handy's own windows needs the main thread free.
                                std::thread::Builder::new()
                                    .name("paste".into())
                                    .spawn(move || {
                                        if rm_for_paste.was_cancelled_since(cancel_generation) {
                                            debug!(
                                                "Transcription operation cancelled before paste"
                                            );
                                            utils::hide_recording_overlay(&ah_clone);
                                            set_tray_state(&ah_clone, TrayIconState::Idle);
                                            return;
                                        }

                                        // A new session may have taken over the
                                        // UI while this paste ran.
                                        let owns_ui =
                                            || RECORDING_SESSION.load(Ordering::SeqCst) == session;
                                        let (outcome, notice) = match utils::paste(
                                            final_text,
                                            ah_clone.clone(),
                                            #[cfg(target_os = "macos")]
                                            recording_frontmost_pid,
                                        ) {
                                            Ok(()) => {
                                                debug!(
                                                    "Text pasted successfully in {:?}",
                                                    paste_time.elapsed()
                                                );
                                                // Leave a newer session's notice alone.
                                                if owns_ui() {
                                                    notices::clear(
                                                        &ah_clone,
                                                        NoticeSource::Dictation,
                                                    );
                                                }
                                                let notice = post_process_failed.then(|| {
                                                    Notice::new(
                                                        NoticeCode::PostProcessFailed,
                                                        NoticeSource::Dictation,
                                                    )
                                                });
                                                (TranscriptionOutcome::Typed, notice)
                                            }
                                            Err(e) => {
                                                error!("Failed to paste transcription: {}", e);
                                                (
                                                    TranscriptionOutcome::Failed,
                                                    Some(Notice::new(
                                                        NoticeCode::PasteFailed,
                                                        NoticeSource::Dictation,
                                                    )),
                                                )
                                            }
                                        };
                                        match (owns_ui(), notice) {
                                            (true, Some(notice)) => {
                                                notices::raise(&ah_clone, notice)
                                            }
                                            (true, None) => {
                                                utils::hide_recording_overlay(&ah_clone)
                                            }
                                            (false, Some(notice)) => {
                                                notices::raise_without_overlay(&ah_clone, notice)
                                            }
                                            (false, None) => {}
                                        }
                                        if owns_ui() {
                                            set_tray_state(&ah_clone, TrayIconState::Idle);
                                        }
                                        emit_transcription_complete(
                                            &ah_clone,
                                            outcome,
                                            sample_count,
                                            stop_time,
                                        );
                                    })
                                    .map(|thread| {
                                        let _ = thread.join();
                                    })
                                    .unwrap_or_else(|e| {
                                        error!("Failed to start the paste thread: {:?}", e);
                                        notices::raise(
                                            &ah,
                                            Notice::new(
                                                NoticeCode::PasteFailed,
                                                NoticeSource::Dictation,
                                            ),
                                        );
                                        set_tray_state(&ah, TrayIconState::Idle);
                                        emit_transcription_complete(
                                            &ah,
                                            TranscriptionOutcome::Failed,
                                            sample_count,
                                            stop_time,
                                        );
                                    });
                            }
                        }
                        Err(err) => {
                            if rm.was_cancelled_since(cancel_generation) {
                                debug!(
                                    "Transcription operation cancelled after transcription error"
                                );
                                utils::hide_recording_overlay(&ah);
                                set_tray_state(&ah, TrayIconState::Idle);
                                return;
                            }

                            error!("Transcription failed: {}", err);
                            notices::raise(
                                &ah,
                                Notice::new(
                                    NoticeCode::TranscriptionFailed,
                                    NoticeSource::Dictation,
                                )
                                .with_detail(err.to_string()),
                            );
                            // Save entry with empty text so user can retry
                            if wav_saved {
                                match hm.save_entry(
                                    file_name,
                                    String::new(),
                                    post_process,
                                    None,
                                    None,
                                    None,
                                ) {
                                    Ok(retained) => {
                                        if let Some(pending) = &mut pending_recording {
                                            pending.retain_if(retained);
                                        }
                                    }
                                    Err(save_err) => {
                                        error!("Failed to save failed history entry: {}", save_err)
                                    }
                                }
                            }
                            set_tray_state(&ah, TrayIconState::Idle);
                            emit_transcription_complete(
                                &ah,
                                TranscriptionOutcome::Failed,
                                sample_count,
                                stop_time,
                            );
                        }
                    }
                }
            } else {
                debug!("No samples retrieved from recording stop");
                utils::hide_recording_overlay(&ah);
                set_tray_state(&ah, TrayIconState::Idle);
                if !rm.was_cancelled_since(cancel_generation) {
                    emit_transcription_complete(&ah, TranscriptionOutcome::Empty, 0, stop_time);
                }
            }
        });

        debug!(
            "TranscribeAction::stop completed in {:?}",
            stop_time.elapsed()
        );
    }
}

// Cancel Action
struct CancelAction;

impl ShortcutAction for CancelAction {
    fn start(&self, app: &AppHandle, _binding_id: &str, _shortcut_str: &str) {
        utils::cancel_current_operation(app);
    }

    fn stop(&self, _app: &AppHandle, _binding_id: &str, _shortcut_str: &str) {
        // Nothing to do on stop for cancel
    }
}

pub static ACTION_MAP: Lazy<HashMap<String, Arc<dyn ShortcutAction>>> = Lazy::new(|| {
    let mut map = HashMap::new();
    for id in ["push_to_talk", "hands_free"] {
        map.insert(
            id.to_string(),
            Arc::new(TranscribeAction) as Arc<dyn ShortcutAction>,
        );
    }
    map.insert(
        "cancel".to_string(),
        Arc::new(CancelAction) as Arc<dyn ShortcutAction>,
    );
    map
});

#[cfg(test)]
mod tests {
    #[test]
    fn uncommitted_recordings_are_removed_on_early_return() {
        let path =
            std::env::temp_dir().join(format!("haas-pending-test-{}.wav", std::process::id()));
        std::fs::write(&path, b"partial").unwrap();
        {
            let _pending = super::PendingRecording {
                path: path.clone(),
                retained: false,
            };
        }
        assert!(!path.exists());
        std::fs::write(&path, b"retained").unwrap();
        {
            let _pending = super::PendingRecording {
                path: path.clone(),
                retained: true,
            };
        }
        assert!(path.exists());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn sanitizer_removes_controls_ansi_and_hidden_unicode() {
        let reply = "\u{1b}[31m日\u{1b}[0m本\u{7}\r\u{202e}語\u{2066}\u{200d}\u{feff}\n\ttext\n\n";
        assert_eq!(
            super::sanitize_post_processed_text(reply, "日本語"),
            Some("日本語\n\ttext".into())
        );
        assert_eq!(
            super::sanitize_post_processed_text(
                "a\u{1b}]title\u{7}b\u{9b}31mc\u{1b}Pignored\u{1b}\\d",
                "abcd"
            ),
            Some("abcd".into())
        );
        assert_eq!(
            super::sanitize_post_processed_text("\u{1b}]unterminated", "text"),
            None
        );
    }

    #[test]
    fn sanitizer_falls_back_for_blank_and_excessive_replies() {
        assert_eq!(
            super::sanitize_post_processed_text("\u{0}\u{200b}\n\t", "hello"),
            None
        );
        assert_eq!(
            super::sanitize_post_processed_text(&"a".repeat(204), "a"),
            None
        );
        assert_eq!(
            super::sanitize_post_processed_text(&"日".repeat(203), "日").map(|s| s.chars().count()),
            Some(203)
        );
        assert_eq!(
            super::sanitize_post_processed_text("hello\nworld\t!\n", "hello"),
            Some("hello\nworld\t!".into())
        );
    }

    use super::{
        complete_unless_cancelled, is_blank_transcription, non_blank_post_processed_text,
        post_process_transcription, process_transcription_with_mode, render_rewrite_prompt,
        strip_invisible_chars, strip_think_block, PostProcessOutcome,
    };
    use crate::settings::{get_default_settings, AppSettings, RewriteMode, VocabularyEntry};
    use std::future;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    /// Settings that run unstructured post-processing against `base_url`.
    fn post_process_settings(base_url: &str) -> AppSettings {
        let mut settings = get_default_settings();
        // Keep network tests independent of the user's OpenRouter environment key.
        let provider = settings.post_process_provider_mut("custom").unwrap();
        provider.base_url = base_url.to_string();
        let profile = &mut settings.rewrite_profiles.restructure;
        profile.provider_id = "custom".to_string();
        profile.model = "model".to_string();
        settings
    }

    /// Answers one chat completion request with `body`, and returns its URL.
    fn serve_once(body: &'static str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = [0; 8192];
            let _ = stream.read(&mut request);
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(response.as_bytes()).unwrap();
        });
        format!("http://{address}")
    }

    fn run_post_process(settings: &AppSettings, transcription: &str) -> PostProcessOutcome {
        tauri::async_runtime::block_on(post_process_transcription(
            settings,
            &settings.rewrite_profiles.restructure,
            transcription,
        ))
    }

    #[test]
    fn blank_speech_is_skipped_but_missing_setup_failed() {
        let settings = post_process_settings("http://127.0.0.1:1");
        assert_eq!(
            run_post_process(&settings, "  "),
            PostProcessOutcome::Skipped
        );

        let mut settings = post_process_settings("http://127.0.0.1:1");
        settings.rewrite_profiles.restructure.model.clear();
        assert_eq!(
            run_post_process(&settings, "hello"),
            PostProcessOutcome::Failed
        );
    }

    #[test]
    fn rewrite_prompt_expands_vocabulary_and_inserts_values_literally() {
        let template = "${vocabulary}: ${output}";
        let entries = [
            VocabularyEntry {
                written: "Haas".into(),
                readings: vec!["ハース".into()],
            },
            VocabularyEntry {
                written: "${output}".into(),
                readings: vec![],
            },
        ];
        assert_eq!(
            render_rewrite_prompt(template, "${vocabulary}", &entries),
            "Haas\n${output}: ${vocabulary}"
        );
        assert_eq!(
            render_rewrite_prompt(template, "認識結果", &[]),
            "(なし): 認識結果"
        );
    }

    #[test]
    fn transcription_uses_the_requested_mode_and_its_profile() {
        let url = serve_once(r#"{"choices":[{"message":{"content":"校正済み"}}]}"#);
        let mut settings = post_process_settings(&url);
        settings.rewrite_profiles.correct = settings.rewrite_profiles.restructure.clone();
        settings.rewrite_profiles.correct.prompt = "校正 ${output}".into();
        settings.rewrite_profiles.restructure.model.clear();
        let off = tauri::async_runtime::block_on(process_transcription_with_mode(
            &settings,
            "認識結果",
            RewriteMode::Off,
        ));
        assert_eq!(off.final_text, "認識結果");
        assert!(!off.post_process_failed);
        let corrected = tauri::async_runtime::block_on(process_transcription_with_mode(
            &settings,
            "認識結果",
            RewriteMode::Correct,
        ));
        assert_eq!(corrected.final_text, "校正済み");
        assert_eq!(
            corrected.post_process_prompt.as_deref(),
            Some("校正 ${output}")
        );
    }

    #[test]
    fn a_post_processing_reply_is_done() {
        let url = serve_once(r#"{"choices":[{"message":{"content":"polished"}}]}"#);
        assert_eq!(
            run_post_process(&post_process_settings(&url), "hello"),
            PostProcessOutcome::Done("polished".to_string())
        );
    }

    #[test]
    fn a_post_processing_reply_with_no_content_failed() {
        let url = serve_once(r#"{"choices":[]}"#);
        assert_eq!(
            run_post_process(&post_process_settings(&url), "hello"),
            PostProcessOutcome::Failed
        );
    }

    #[test]
    fn blank_transcription_is_detected() {
        assert!(is_blank_transcription(""));
        assert!(is_blank_transcription("   "));
        assert!(is_blank_transcription("\t\n  \r\n"));
    }

    #[test]
    fn non_blank_transcription_is_kept() {
        assert!(!is_blank_transcription("hello"));
        assert!(!is_blank_transcription("  hello  "));
    }

    #[test]
    fn blank_post_processed_text_is_rejected() {
        for text in ["", "   ", "\t\n\r\n", "\u{00A0}\u{2003}"] {
            assert_eq!(non_blank_post_processed_text(text.to_string()), None);
        }
    }

    #[test]
    fn cleaned_empty_post_processed_text_is_rejected() {
        for text in [
            "\u{200B}\u{200C}\u{200D}\u{FEFF}",
            "<think>reasoning only</think>",
            "<think>reasoning only</think>\n\u{200B} ",
        ] {
            let text = strip_invisible_chars(strip_think_block(text));
            assert_eq!(non_blank_post_processed_text(text), None);
        }
    }

    #[test]
    fn non_blank_post_processed_text_is_preserved() {
        for text in ["Cleaned text.", "  정리된 문장입니다.\n", "0"] {
            assert_eq!(
                non_blank_post_processed_text(text.to_string()),
                Some(text.to_string())
            );
        }
    }

    #[test]
    fn completed_operation_returns_its_output() {
        let result = tauri::async_runtime::block_on(complete_unless_cancelled(
            future::ready("done"),
            || false,
        ));

        assert_eq!(result, Some("done"));
    }

    #[test]
    fn pending_operation_stops_after_cancellation() {
        let cancelled = Arc::new(AtomicBool::new(false));
        let cancelled_for_thread = Arc::clone(&cancelled);
        let cancel_thread = thread::spawn(move || {
            thread::sleep(Duration::from_millis(10));
            cancelled_for_thread.store(true, Ordering::Release);
        });

        let result = tauri::async_runtime::block_on(complete_unless_cancelled(
            future::pending::<()>(),
            || cancelled.load(Ordering::Acquire),
        ));

        cancel_thread.join().unwrap();
        assert_eq!(result, None);
    }

    #[test]
    fn leading_think_block_is_stripped() {
        assert_eq!(
            strip_think_block("<think>pondering...</think>Cleaned text."),
            "Cleaned text."
        );
        assert_eq!(
            strip_think_block("  \n<think>multi\nline</think>\n  Cleaned text."),
            "Cleaned text."
        );
    }

    #[test]
    fn content_without_think_block_is_unchanged() {
        assert_eq!(strip_think_block("Cleaned text."), "Cleaned text.");
        assert_eq!(
            strip_think_block("Mentions <think> mid-sentence."),
            "Mentions <think> mid-sentence."
        );
        // Unclosed block: leave untouched rather than guess
        assert_eq!(
            strip_think_block("<think>never closed"),
            "<think>never closed"
        );
    }
}
