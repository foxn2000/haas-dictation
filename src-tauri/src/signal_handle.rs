use crate::{settings::get_settings, TranscriptionCoordinator};
#[cfg(unix)]
use log::debug;
use log::{info, warn};
use tauri::{AppHandle, Manager};

#[cfg(target_os = "macos")]
use signal_hook::consts::SIGUSR1;
#[cfg(unix)]
use signal_hook::consts::SIGUSR2;
#[cfg(unix)]
use signal_hook::iterator::Signals;
#[cfg(unix)]
use std::thread;

/// Send a transcription input to the coordinator.
/// Used by signal handlers, CLI flags, and any other external trigger.
pub fn send_transcription_input(app: &AppHandle, binding_id: &str, source: &str) {
    dispatch_if_allowed(
        get_settings(app).allow_external_recording_control,
        source,
        || {
            if let Some(c) = app.try_state::<TranscriptionCoordinator>() {
                c.send_external_input(binding_id, source);
            } else {
                warn!("TranscriptionCoordinator not initialized");
            }
        },
    );
}

fn dispatch_if_allowed(enabled: bool, source: &str, dispatch: impl FnOnce()) {
    if !enabled {
        info!("Ignoring external recording control from {source}: disabled in settings");
        return;
    }
    dispatch();
}

/// Listen for Unix signals that remotely toggle transcription.
///
/// SIGUSR2 toggles plain transcription on all Unix platforms. SIGUSR1
/// (transcription with post-processing) is only handled on macOS: on Linux,
/// WebKitGTK's JavaScriptCore garbage collector sends SIGUSR1 to its own
/// threads to suspend them, so handling it caused phantom recordings on every
/// GC cycle (#1660). Linux users should use `handy --toggle-post-process`
/// instead.
#[cfg(unix)]
pub fn setup_signal_handler(app_handle: AppHandle) {
    #[cfg(target_os = "macos")]
    let mut signals =
        Signals::new([SIGUSR1, SIGUSR2]).expect("failed to register transcription signal handlers");
    #[cfg(not(target_os = "macos"))]
    let mut signals =
        Signals::new([SIGUSR2]).expect("failed to register transcription signal handlers");
    #[cfg(target_os = "macos")]
    debug!("Signal handlers registered (SIGUSR1, SIGUSR2)");
    #[cfg(not(target_os = "macos"))]
    debug!("Signal handler registered (SIGUSR2; SIGUSR1 is left to WebKitGTK)");
    thread::spawn(move || {
        for sig in signals.forever() {
            let (binding_id, signal_name) = match sig {
                #[cfg(target_os = "macos")]
                SIGUSR1 => ("hands_free", "SIGUSR1"),
                SIGUSR2 => ("hands_free", "SIGUSR2"),
                _ => continue,
            };
            send_transcription_input(&app_handle, binding_id, signal_name);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::AppSettings;

    #[test]
    fn external_recording_inputs_require_opt_in() {
        let defaults = AppSettings::default();
        let existing: AppSettings = serde_json::from_str("{}").unwrap();
        let opted_in: AppSettings =
            serde_json::from_str(r#"{"allow_external_recording_control":true}"#).unwrap();
        for source in ["CLI", "SIGUSR1", "SIGUSR2"] {
            for settings in [&defaults, &existing] {
                dispatch_if_allowed(settings.allow_external_recording_control, source, || {
                    panic!("{source} dispatched recording input without permission")
                });
            }
            let mut dispatched = false;
            dispatch_if_allowed(opted_in.allow_external_recording_control, source, || {
                dispatched = true;
            });
            assert!(dispatched, "{source} should dispatch after opt-in");
        }
    }
}
