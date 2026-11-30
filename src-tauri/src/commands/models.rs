use crate::managers::audio::AudioRecordingManager;
use crate::managers::model::{ModelInfo, ModelManager};
use crate::managers::transcription::{ModelStateChanged, TranscriptionManager};
use crate::notices::{self, NoticeSource};
use crate::settings::{get_settings, write_settings, ModelUnloadTimeout};
use log::error;
use std::sync::Arc;
use tauri::{AppHandle, Manager, State};
use tauri_specta::Event;

#[tauri::command]
#[specta::specta]
pub async fn get_available_models(
    model_manager: State<'_, Arc<ModelManager>>,
) -> Result<Vec<ModelInfo>, String> {
    Ok(model_manager.get_available_models())
}
#[tauri::command]
#[specta::specta]
pub async fn download_model(
    model_manager: State<'_, Arc<ModelManager>>,
    model_id: String,
    quant: Option<String>,
) -> Result<(), String> {
    model_manager
        .download_model(&model_id, quant.as_deref())
        .await
        .map_err(|e| e.to_string())
}
#[tauri::command]
#[specta::specta]
pub async fn delete_model(
    app_handle: AppHandle,
    model_manager: State<'_, Arc<ModelManager>>,
    transcription_manager: State<'_, Arc<TranscriptionManager>>,
    model_id: String,
    // Re-fetch replaces just the selected file. The Delete action omits this.
    selected_only: Option<bool>,
) -> Result<(), String> {
    let tm = Arc::clone(&transcription_manager);
    let manager = Arc::clone(&model_manager);
    tauri::async_runtime::spawn_blocking(move || {
        let _loading = tm
            .try_start_loading()
            .ok_or_else(|| "Model load already in progress".to_string())?;
        if model_in_use(&app_handle, &tm) {
            return Err("Model is in use".to_string());
        }
        manager
            .delete_model(&model_id, selected_only.unwrap_or(false), || {
                tm.unload_model()
            })
            .map_err(|e| {
                error!("Model delete failed for {}: {}", model_id, e);
                e.to_string()
            })
    })
    .await
    .map_err(|e| e.to_string())?
}

fn model_in_use(app: &AppHandle, tm: &TranscriptionManager) -> bool {
    tm.job_active()
        || crate::tray::dictation_in_progress(app)
        || crate::overlay::is_session_showing()
        || app.state::<Arc<AudioRecordingManager>>().is_recording()
}

/// Shared logic for switching the active model, used by both the Tauri command
/// and the tray menu handler.
///
/// Validates the model, updates the persisted setting, and loads the model
/// unless the unload timeout is set to "Immediately" (in which case the model
/// will be loaded on-demand during the next transcription).
pub fn switch_active_model(app: &AppHandle, model_id: &str) -> Result<(), String> {
    let model_manager = app.state::<Arc<ModelManager>>();
    let transcription_manager = app.state::<Arc<TranscriptionManager>>();
    transcription_manager.ensure_model_unlocked()?;

    // Atomically claim the loading slot — prevents concurrent model loads
    // from tray double-clicks or overlapping commands. The guard resets the
    // flag on drop (including early returns, errors, and panics).
    let _loading_guard = transcription_manager
        .try_start_loading()
        .ok_or_else(|| "Model load already in progress".to_string())?;

    let model = model_manager
        .get_model_info(model_id)
        .ok_or_else(|| format!("Model not found: {model_id}"))?;
    let quant = model
        .selected_quant
        .as_deref()
        .ok_or_else(|| format!("Model has no catalog files: {model_id}"))?;
    if !model.is_downloaded {
        return Err(format!("Model not downloaded: {model_id} ({quant})"));
    }
    apply_model_selection(app, &transcription_manager, &model, quant)
}

fn apply_model_selection(
    app: &AppHandle,
    transcription_manager: &TranscriptionManager,
    model: &ModelInfo,
    quant: &str,
) -> Result<(), String> {
    let model_id = &model.id;
    let settings = get_settings(app);
    let was_loaded = transcription_manager.is_model_loaded();
    if settings.model_unload_timeout != ModelUnloadTimeout::Immediately || was_loaded {
        if let Err(error) = transcription_manager.load_model_for_quant(model_id, quant) {
            // The supervisor replaces its worker in place. Restore the
            // previous selection's engine if replacement failed after unload.
            if was_loaded && !transcription_manager.is_model_loaded() {
                if let Err(restore_error) =
                    transcription_manager.load_model(&settings.selected_model)
                {
                    error!("Could not restore the previous model: {restore_error}");
                }
            }
            notices::raise(
                app,
                transcription_manager.model_load_notice(model_id, &error, NoticeSource::Model),
            );
            return Err(error.to_string());
        }
    }

    // Re-read before saving so settings changed during loading are retained.
    let mut settings = get_settings(app);
    settings.selected_model = model_id.to_string();
    settings.selected_model_quant =
        (Some(quant) != model.default_quant.as_deref()).then(|| quant.to_string());
    write_settings(app, settings);
    let _ = (ModelStateChanged {
        event_type: "selection_changed".to_string(),
        model_id: Some(model_id.to_string()),
        model_name: Some(model.name.clone()),
        error: None,
    })
    .emit(app);
    Ok(())
}

#[tauri::command]
#[specta::specta]
pub async fn cancel_download(
    model_manager: State<'_, Arc<ModelManager>>,
    model_id: String,
) -> Result<(), String> {
    model_manager
        .cancel_download(&model_id)
        .map_err(|e| e.to_string())
}

#[tauri::command]
#[specta::specta]
pub fn set_model_quant(
    app_handle: AppHandle,
    model_manager: State<'_, Arc<ModelManager>>,
    transcription_manager: State<'_, Arc<TranscriptionManager>>,
    model_id: String,
    quant: String,
) -> Result<(), String> {
    const BUSY: &str = "録音や認識が終わってから切り替えてください。";
    let _loading = transcription_manager
        .try_start_loading()
        .ok_or_else(|| BUSY.to_string())?;
    let model = model_manager
        .get_model_info(&model_id)
        .ok_or_else(|| "認識モデルが見つかりません。".to_string())?;
    let file = model
        .quants
        .iter()
        .find(|file| file.quant == quant)
        .ok_or_else(|| "選択した量子化はカタログにありません。".to_string())?;
    if !file.is_downloaded || model.downloading_quant.as_deref() == Some(&quant) {
        return Err("先に取得してください。".to_string());
    }

    if model_in_use(&app_handle, &transcription_manager) {
        return Err(BUSY.to_string());
    }
    if model.selected_quant.as_deref() == Some(&quant) {
        return Ok(());
    }
    apply_model_selection(&app_handle, &transcription_manager, &model, &quant)
}
