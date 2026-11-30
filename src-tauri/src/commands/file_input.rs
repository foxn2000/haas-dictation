use crate::actions::{process_transcription_with_mode, PendingRecording};
use crate::audio_toolkit::{constants::WHISPER_SAMPLE_RATE, decode_audio_file};
use crate::managers::{
    history::HistoryManager,
    model::ModelManager,
    transcription::{ChunkControl, Transcription, TranscriptionManager},
};
use crate::settings::{get_settings, RecordingRetentionPeriod, RewriteMode};
use serde::Serialize;
use specta::Type;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, DragDropEvent, Manager, WebviewWindow, Window, WindowEvent};
use tauri_plugin_dialog::DialogExt;

const EXTENSIONS: &[&str] = &["wav", "mp3", "m4a", "aac", "flac", "ogg", "aiff"];
const SELECT_FILE_AGAIN: &str = "ファイルを選び直してください。";
const PICKER_FAILED: &str = "ファイル選択画面を開けませんでした。";
const TRANSCRIPTION_FAILED: &str = "音声を文字起こしできませんでした。";

#[derive(Default)]
pub(crate) struct SelectedAudioFiles(Mutex<HashSet<PathBuf>>);

impl SelectedAudioFiles {
    fn register(&self, path: &Path) -> Result<(), String> {
        let path = path.canonicalize().map_err(|_| SELECT_FILE_AGAIN)?;
        if !path.is_file() {
            return Err(SELECT_FILE_AGAIN.into());
        }
        self.0.lock().unwrap().insert(path);
        Ok(())
    }

    fn consume(&self, path: &Path) -> Result<PathBuf, String> {
        let path = path.canonicalize().map_err(|_| SELECT_FILE_AGAIN)?;
        if !self.0.lock().unwrap().remove(&path) {
            return Err(SELECT_FILE_AGAIN.into());
        }
        Ok(path)
    }
}

pub fn register_drop_handler(window: &WebviewWindow) {
    let app = window.app_handle().clone();
    window.on_window_event(move |event| {
        let WindowEvent::DragDrop(DragDropEvent::Drop { paths, .. }) = event else {
            return;
        };
        let history = app.state::<Arc<HistoryManager>>();
        let recordings = history.recordings_dir().canonicalize().ok();
        let scope = app.asset_protocol_scope();
        let selected = app.state::<SelectedAudioFiles>();
        // Both window listeners finish on the main thread before WebKit can service the drop IPC.
        for path in paths {
            let is_file = path.is_file();
            let in_recordings = recordings.as_ref().is_some_and(|recordings| {
                path.canonicalize()
                    .is_ok_and(|path| path.starts_with(recordings))
            });
            if !in_recordings {
                let result = if is_file {
                    scope.forbid_file(path)
                } else {
                    scope.forbid_directory(path, true)
                };
                if result.is_err() {
                    log::warn!("Failed to revoke asset access for a dropped path");
                }
            }
            if is_file {
                let _ = selected.register(path);
            }
        }
    });
}

#[tauri::command]
#[specta::specta]
pub(crate) async fn pick_audio_file(window: Window) -> Result<Option<String>, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let app = window.app_handle();
        let dialog = app.dialog().file().add_filter("音声ファイル", EXTENSIONS);
        #[cfg(any(windows, target_os = "macos"))]
        let dialog = dialog.set_parent(&window);
        let Some(file) = dialog.blocking_pick_file() else {
            return Ok(None);
        };
        let path = file
            .simplified()
            .into_path()
            .map_err(|_| SELECT_FILE_AGAIN)?;
        let path_string = path.to_str().ok_or(SELECT_FILE_AGAIN)?.to_owned();
        app.state::<SelectedAudioFiles>().register(&path)?;
        Ok(Some(path_string))
    })
    .await
    .map_err(|_| PICKER_FAILED.to_string())?
}

#[derive(Serialize, Type)]
pub(crate) struct FileTranscription {
    pub transcription_text: String,
    pub post_processed_text: Option<String>,
    pub post_process_failed: bool,
    pub duration_seconds: f64,
    pub history_save_failed: bool,
}

#[tauri::command]
#[specta::specta]
pub(crate) async fn transcribe_audio_file(
    app: AppHandle,
    path: String,
) -> Result<FileTranscription, String> {
    tauri::async_runtime::spawn_blocking(move || transcribe_file(&app, Path::new(&path)))
        .await
        .map_err(|_| TRANSCRIPTION_FAILED.to_string())?
}

fn supports_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            EXTENSIONS
                .iter()
                .any(|allowed| extension.eq_ignore_ascii_case(allowed))
        })
}

fn transcribe_file(app: &AppHandle, path: &Path) -> Result<FileTranscription, String> {
    let selected_path = app.state::<SelectedAudioFiles>().consume(path)?;
    if !supports_extension(path) {
        return Err("この拡張子には対応していません。".into());
    }

    let tm = app.state::<Arc<TranscriptionManager>>();
    let control = tm
        .begin_file_input()
        .ok_or("別の音声ファイルを文字起こし中です。")?;
    let settings = get_settings(app);
    let mode = settings.rewrite_mode;
    app.state::<Arc<ModelManager>>()
        .get_model_path_for_quant(
            &settings.selected_model,
            settings.selected_model_quant.as_deref(),
        )
        .map_err(|_| "音声認識の設定でモデルを取得してください。")?;

    let samples = decode_audio_file(&selected_path).map_err(|error| error.to_string())?;
    let duration_seconds = samples.len() as f64 / f64::from(WHISPER_SAMPLE_RATE);

    let history = app.state::<Arc<HistoryManager>>();
    let file_name = format!(
        "handy-file-{}.wav",
        chrono::Utc::now().timestamp_nanos_opt().unwrap_or_default()
    );
    let mut history_save_failed = false;
    let mut pending = if settings.recording_retention_period == RecordingRetentionPeriod::Never {
        None
    } else {
        match PendingRecording::save(history.recordings_dir().join(&file_name), &samples) {
            Ok(recording) => Some(recording),
            Err(_) => {
                history_save_failed = true;
                None
            }
        }
    };

    // Wait before model loading as well as between recognition chunks.
    control.proceed();
    let transcription = tm
        .transcribe_in_chunks(samples, &control)
        .map_err(|_| TRANSCRIPTION_FAILED)?
        .ok_or(TRANSCRIPTION_FAILED)?;
    if transcription.text.trim().is_empty() {
        return Err("音声から発話を認識できませんでした。".into());
    }
    let processed = tauri::async_runtime::handle().block_on(process_transcription_with_mode(
        &settings,
        &transcription.text,
        mode,
    ));

    if let Some(recording) = &mut pending {
        let source_name = path.file_name().map(|name| name.to_string_lossy().into());
        match history.save_entry_with_source(
            file_name,
            Transcription {
                text: transcription.text.clone(),
                language: transcription.language,
            },
            mode != RewriteMode::Off,
            processed.post_processed_text.clone(),
            processed.post_process_prompt,
            source_name,
        ) {
            Ok(retained) => recording.retain_if(retained),
            Err(_) => history_save_failed = true,
        }
    }

    Ok(FileTranscription {
        transcription_text: transcription.text,
        post_processed_text: processed.post_processed_text,
        post_process_failed: processed.post_process_failed,
        duration_seconds,
        history_save_failed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_registered_path_after_normalization() {
        let directory = tempfile::tempdir().unwrap();
        let nested = directory.path().join("nested");
        std::fs::create_dir(&nested).unwrap();
        let file = directory.path().join("selected.wav");
        std::fs::File::create(&file).unwrap();
        let selected = SelectedAudioFiles::default();
        selected.register(&file).unwrap();
        let equivalent_path = nested.join("..").join("selected.wav");
        assert_eq!(
            selected.consume(&equivalent_path).unwrap(),
            file.canonicalize().unwrap()
        );
    }

    #[test]
    fn rejects_unregistered_file_even_when_another_is_selected() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let unselected = tempfile::NamedTempFile::new().unwrap();
        let selected = SelectedAudioFiles::default();
        selected.register(file.path()).unwrap();
        assert_eq!(
            selected.consume(unselected.path()).unwrap_err(),
            SELECT_FILE_AGAIN
        );
        assert!(selected.consume(file.path()).is_ok());
    }

    #[test]
    fn rejects_reuse_of_a_consumed_selection() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let selected = SelectedAudioFiles::default();
        selected.register(file.path()).unwrap();
        assert!(selected.consume(file.path()).is_ok());
        assert_eq!(
            selected.consume(file.path()).unwrap_err(),
            SELECT_FILE_AGAIN
        );
    }

    #[test]
    fn accepts_only_supported_extensions_ignoring_case() {
        for name in [
            "録音.WAV",
            "speech.mp3",
            "speech.M4a",
            "speech.aac",
            "speech.flac",
            "speech.ogg",
            "speech.aiff",
        ] {
            assert!(supports_extension(Path::new(name)), "{name}");
        }
        for name in ["wav", ".wav", "speech.wav.txt", "speech.", "speech.mp4"] {
            assert!(!supports_extension(Path::new(name)), "{name}");
        }
    }
}
