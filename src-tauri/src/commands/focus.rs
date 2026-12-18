//! Speaker enrollment uses the selected microphone but never enters dictation,
//! history, or the webview. Only status flags cross the webview boundary.
use crate::focus;
use crate::managers::{
    audio::{AudioRecordingManager, RecordingSource},
    model::ModelManager,
    transcription::TranscriptionManager,
};
use crate::settings::{get_settings, try_write_settings};
use serde::Serialize;
use specta::Type;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tauri::{AppHandle, Manager, State, Window};

const TASK_FAILED: &str = "声の登録処理に失敗しました。もう一度お試しください。";
const BUSY: &str = "録音や認識が終わってから操作してください。";
const NEED_MODEL: &str = "音声認識の設定で声紋登録用モデルを取得してください。";

// A take has the same ID from the UI's start request through cancellation,
// including while the recorder is still waiting for the first input.
static ENROLLMENT: Mutex<Option<u32>> = Mutex::new(None);

#[derive(Serialize, Type)]
pub(crate) struct FocusStatus {
    registered: bool,
    model_ready: bool,
}

#[tauri::command]
#[specta::specta]
pub(crate) async fn get_focus_status(app: AppHandle) -> Result<FocusStatus, String> {
    tauri::async_runtime::spawn_blocking(move || {
        Ok(FocusStatus {
            registered: focus::has_voiceprint()?,
            model_ready: app.state::<Arc<ModelManager>>().speaker_model().is_some(),
        })
    })
    .await
    .map_err(|_| TASK_FAILED)?
}

#[tauri::command]
#[specta::specta]
pub(crate) async fn prepare_focus_model(
    manager: State<'_, Arc<ModelManager>>,
) -> Result<(), String> {
    manager.prepare_speaker_model().await
}

fn ensure_idle(app: &AppHandle) -> Result<(), String> {
    if app.state::<Arc<AudioRecordingManager>>().is_recording()
        || app.state::<Arc<TranscriptionManager>>().job_active()
        || crate::tray::dictation_in_progress(app)
    {
        return Err(BUSY.into());
    }
    Ok(())
}

#[tauri::command]
#[specta::specta]
pub(crate) async fn start_focus_recording(
    window: Window,
    session_id: u32,
    microphone: Option<String>,
) -> Result<(), String> {
    let app = window.app_handle().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let mut current = ENROLLMENT.lock().map_err(|_| TASK_FAILED)?;
        let app = window.app_handle();
        ensure_idle(app)?;
        if !crate::permissions::microphone_granted() {
            return Err("マイクへのアクセスを許可してください。".to_string());
        }
        if app.state::<Arc<ModelManager>>().speaker_model().is_none() {
            return Err(NEED_MODEL.into());
        }
        if !window.is_focused().unwrap_or(false) {
            return Err("音声認識の画面に戻って録音してください。".into());
        }
        if get_settings(app).selected_microphone != microphone {
            return Err("マイクの設定が変わりました。入力先を確認してやり直してください。".into());
        }
        let audio = app.state::<Arc<AudioRecordingManager>>();
        let ready = audio.start_enrollment(microphone.as_deref()).map_err(|_| {
            "表示中のマイクを確認できません。「マイク」で入力先を選び直してください。"
        })?;
        *current = Some(session_id);
        drop(current);
        if !ready.wait_for_input(Duration::from_secs(5)) {
            return Err(if discard(app, Some(session_id))? {
                "マイクからの入力を確認できませんでした。".into()
            } else {
                "登録用の録音が中止されました。".into()
            });
        }
        if *ENROLLMENT.lock().map_err(|_| TASK_FAILED)? != Some(session_id) {
            return Err("登録用の録音が中止されました。".into());
        }
        Ok::<_, String>(())
    })
    .await
    .map_err(|_| TASK_FAILED)??;

    // Bound microphone use even if the webview disappears or its timer stalls.
    tauri::async_runtime::spawn(async move {
        tokio::time::sleep(Duration::from_secs(30)).await;
        let _ = tauri::async_runtime::spawn_blocking(move || discard(&app, Some(session_id))).await;
    });
    Ok(())
}

fn discard(app: &AppHandle, expected: Option<u32>) -> Result<bool, String> {
    let mut current = ENROLLMENT.lock().map_err(|_| TASK_FAILED)?;
    if current.is_none() || (expected.is_some() && *current != expected) {
        return Ok(false);
    }
    *current = None;
    let audio = app.state::<Arc<AudioRecordingManager>>();
    audio.stop_recording(RecordingSource::Enrollment, audio.cancel_generation());
    Ok(true)
}

pub(crate) fn cancel_on_leave(app: &AppHandle) {
    let app = app.clone();
    tauri::async_runtime::spawn_blocking(move || discard(&app, None));
}

#[tauri::command]
#[specta::specta]
pub(crate) async fn cancel_focus_recording(app: AppHandle, session_id: u32) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || discard(&app, Some(session_id)).map(|_| ()))
        .await
        .map_err(|_| TASK_FAILED)?
}

fn save_focus(app: &AppHandle, enabled: bool) -> Result<(), String> {
    let mut settings = get_settings(app);
    settings.focus_enabled = enabled;
    try_write_settings(app, settings)
}

#[tauri::command]
#[specta::specta]
pub(crate) async fn finish_focus_recording(window: Window, session_id: u32) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || {
        let app = window.app_handle();
        let mut current = ENROLLMENT.lock().map_err(|_| TASK_FAILED)?;
        if *current != Some(session_id) {
            return Err("録音が終了しました。もう一度録音してください。".to_string());
        }
        *current = None;
        let audio = app.state::<Arc<AudioRecordingManager>>();
        let samples = audio
            .stop_recording(RecordingSource::Enrollment, audio.cancel_generation())
            .ok_or("登録用の録音が中止されました。")?;
        if !window.is_focused().unwrap_or(false) {
            return Err("画面を離れたため声の登録を中止しました。".into());
        }
        if samples.is_empty() {
            return Err(
                "声が検出されませんでした。マイクを確認してもう一度録音してください。".into(),
            );
        }
        let model = app
            .state::<Arc<ModelManager>>()
            .speaker_model()
            .ok_or(NEED_MODEL)?;
        focus::enroll(&model, &samples)?;
        save_focus(app, true).map_err(|_| {
            "声紋は登録されました。設定を保存できなかったため、フォーカスモードの状態を確認してください。".to_string()
        })
    })
    .await
    .map_err(|_| TASK_FAILED)?
}

#[tauri::command]
#[specta::specta]
pub(crate) async fn delete_voiceprint(app: AppHandle) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || {
        let _guard = ENROLLMENT.lock().map_err(|_| TASK_FAILED)?;
        ensure_idle(&app)?;
        focus::delete_voiceprint()?;
        save_focus(&app, false).map_err(|_| {
            "声紋は削除されました。設定を保存できなかったため、フォーカスモードがオフか確認してください。".to_string()
        })
    })
    .await
    .map_err(|_| TASK_FAILED)?
}

#[tauri::command]
#[specta::specta]
pub(crate) async fn change_focus_enabled_setting(
    app: AppHandle,
    enabled: bool,
) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || {
        let _guard = ENROLLMENT.lock().map_err(|_| TASK_FAILED)?;
        ensure_idle(&app)?;
        if enabled {
            focus::load_voiceprint()?;
            // A Keychain authorization dialog can outlast the idle check.
            ensure_idle(&app)?;
        }
        save_focus(&app, enabled)
    })
    .await
    .map_err(|_| TASK_FAILED)?
}

#[tauri::command]
#[specta::specta]
pub(crate) fn change_native_filler_removal_setting(
    app: AppHandle,
    enabled: bool,
) -> Result<(), String> {
    let mut settings = get_settings(&app);
    settings.native_filler_removal_enabled = enabled;
    try_write_settings(&app, settings)
}
