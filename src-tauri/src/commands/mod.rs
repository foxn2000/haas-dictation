pub mod audio;
pub mod file_input;
pub mod focus;
pub mod history;
pub mod models;
pub mod transcription;
pub mod vocabulary_suggestions;

use crate::settings::{get_settings, write_settings, AppSettings};
use crate::utils::cancel_current_operation;
use tauri::{AppHandle, Manager};

#[tauri::command]
#[specta::specta]
pub fn cancel_operation(app: AppHandle) {
    cancel_current_operation(&app);
}
#[tauri::command]
#[specta::specta]
pub fn get_app_settings(app: AppHandle) -> Result<AppSettings, String> {
    Ok(crate::settings::mask_api_keys(get_settings(&app)))
}
#[specta::specta]
#[tauri::command]
pub fn update_custom_vocabulary(
    app: AppHandle,
    entries: Vec<crate::settings::VocabularyEntry>,
) -> Result<(), String> {
    let mut settings = get_settings(&app);
    settings.custom_vocabulary = entries;
    write_settings(&app, settings);
    Ok(())
}

#[specta::specta]
#[tauri::command]
pub fn change_vocabulary_strength_setting(app: AppHandle, strength: f32) -> Result<(), String> {
    let mut settings = get_settings(&app);
    settings.vocabulary_strength = crate::settings::clamp_vocabulary_strength(strength);
    write_settings(&app, settings);
    Ok(())
}

#[specta::specta]
#[tauri::command]
pub async fn get_post_process_key_source(app: AppHandle, provider_id: String) -> String {
    let settings = get_settings(&app);
    crate::llm_client::post_process_key(&settings, &provider_id)
        .await
        .1
        .to_string()
}

/// Check if Apple Intelligence is available on this device.
/// Called by the frontend when the user selects Apple Intelligence provider.
#[specta::specta]
#[tauri::command]
pub fn check_apple_intelligence_available() -> bool {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        crate::apple_intelligence::check_apple_intelligence_availability()
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        false
    }
}

/// Try to initialize Enigo (keyboard/mouse simulation).
/// On macOS, this will return an error if accessibility permissions are not granted.
#[specta::specta]
#[tauri::command]
pub fn initialize_enigo(app: AppHandle) -> Result<(), String> {
    use crate::input::EnigoState;
    if !crate::permissions::accessibility_granted() {
        return Err("アクセシビリティを許可してください".into());
    }

    // Check if already initialized
    if app.try_state::<EnigoState>().is_some() {
        log::debug!("Enigo already initialized");
        return Ok(());
    }

    // Try to initialize
    match EnigoState::new() {
        Ok(enigo_state) => {
            app.manage(enigo_state);
            log::info!("Enigo initialized successfully after permission grant");
            Ok(())
        }
        Err(e) => {
            if cfg!(target_os = "macos") {
                log::warn!(
                    "Failed to initialize Enigo: {} (accessibility permissions may not be granted)",
                    e
                );
            } else {
                log::warn!("Failed to initialize Enigo: {}", e);
            }
            Err(format!("Failed to initialize input system: {}", e))
        }
    }
}

/// Marker state to track if shortcuts have been initialized.
pub struct ShortcutsInitialized;

/// Initialize keyboard shortcuts.
/// On macOS, this should be called after accessibility permissions are granted.
/// This is idempotent - calling it multiple times is safe.
#[specta::specta]
#[tauri::command]
pub fn initialize_shortcuts(app: AppHandle) -> Result<(), String> {
    // Check if already initialized
    if app.try_state::<ShortcutsInitialized>().is_some() {
        log::debug!("Shortcuts already initialized");
        return Ok(());
    }

    if !crate::permissions::accessibility_granted() {
        return Err("アクセシビリティを許可してください".into());
    }
    // Initialize shortcuts
    crate::shortcut::init_shortcuts(&app)?;

    // Mark as initialized before reconciling the macOS Secure Input fallback.
    app.manage(ShortcutsInitialized);
    crate::secure_input::reconcile_fallback(&app);

    log::info!("Shortcuts initialized successfully");
    Ok(())
}

#[tauri::command]
#[specta::specta]
pub fn start_hands_free_recording(app: AppHandle) {
    app.state::<crate::TranscriptionCoordinator>()
        .start_hands_free();
}
