//! Handy-keys based keyboard shortcut implementation
//!
//! This module provides an alternative to Tauri's global-shortcut plugin
//! using the handy-keys library for more control over keyboard events.
//!
//! ## Architecture
//!
//! The implementation uses a dedicated manager thread that owns the `HotkeyManager`:
//!
//! ```text
//! ┌─────────────────┐     commands      ┌──────────────────────┐
//! │   Main Thread   │ ───────────────▶ │   Manager Thread     │
//! │                 │   (via channel)   │                      │
//! │ - register()    │                   │ - owns HotkeyManager │
//! │ - unregister()  │                   │ - polls for events   │
//! └─────────────────┘                   │ - dispatches actions │
//!                                       └──────────────────────┘
//! ```
//!
//! This design ensures thread-safety since `HotkeyManager` is only accessed
//! from a single thread. Commands (register/unregister) are sent via an mpsc
//! channel and responses are synchronously awaited.
//!
//! ## Recording Mode
//!
//! For UI key capture, a separate `KeyboardListener` is created on-demand and
//! polled from a dedicated recording thread. Events are sent on the settings
//! WebView's IPC channel while its window has focus.

use handy_keys::{Hotkey, HotkeyId, HotkeyManager, HotkeyState, KeyEvent, KeyboardListener};
use log::{debug, error, info};
use serde::Serialize;
use specta::Type;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use tauri::{ipc::Channel, AppHandle, Manager, Webview};

use crate::settings::{self, get_settings, ShortcutBinding};

use super::handler::handle_shortcut_event;

/// Commands that can be sent to the hotkey manager thread
enum ManagerCommand {
    Register {
        binding_id: String,
        hotkey_string: String,
        response: Sender<Result<(), String>>,
    },
    Unregister {
        binding_id: String,
        response: Sender<Result<(), String>>,
    },
    Shutdown,
}

/// State for the handy-keys shortcut manager
pub struct HandyKeysState {
    /// Channel to send commands to the manager thread (wrapped in Mutex for Sync)
    command_sender: Mutex<Sender<ManagerCommand>>,
    /// Handle to the manager thread (wrapped in Mutex for Sync, allows proper join on drop)
    thread_handle: Mutex<Option<JoinHandle<()>>>,
    /// Stop flag for the current recording thread, if any.
    recording: Mutex<Option<Arc<AtomicBool>>>,
}

/// Key event sent to frontend during recording mode
#[derive(Debug, Clone, Serialize, Type)]
pub struct FrontendKeyEvent {
    /// Currently pressed modifier keys
    pub modifiers: Vec<String>,
    /// The key that was pressed (if any)
    pub key: Option<String>,
    /// Whether this is a key down event
    pub is_key_down: bool,
    /// The full hotkey string (e.g., "option+space")
    pub hotkey_string: String,
}

#[derive(Debug, Clone, Serialize, Type, tauri_specta::Event)]
pub struct HandyKeysEvent(pub FrontendKeyEvent);

impl HandyKeysState {
    /// Create a new HandyKeysState
    pub fn new(app: AppHandle) -> Result<Self, String> {
        let (cmd_tx, cmd_rx) = mpsc::channel::<ManagerCommand>();

        // Start the manager thread
        let app_clone = app.clone();
        // Create the manager here rather than inside the thread so a startup
        // failure (e.g. missing Accessibility permission) reaches the caller,
        // which can then fall back to the Tauri implementation.
        let manager = HotkeyManager::new_with_blocking()
            .map_err(|e| format!("Failed to create HotkeyManager: {e}"))?;
        let thread_handle = thread::spawn(move || {
            Self::manager_thread(cmd_rx, app_clone, manager);
        });

        Ok(Self {
            command_sender: Mutex::new(cmd_tx),
            thread_handle: Mutex::new(Some(thread_handle)),
            recording: Mutex::new(None),
        })
    }

    /// The main manager thread - owns the HotkeyManager and processes commands
    fn manager_thread(cmd_rx: Receiver<ManagerCommand>, app: AppHandle, manager: HotkeyManager) {
        info!("handy-keys manager thread started");

        // Maps binding IDs to HotkeyIds and hotkey strings
        let mut binding_to_hotkey: HashMap<String, HotkeyId> = HashMap::new();
        let mut hotkey_to_binding: HashMap<HotkeyId, (String, String)> = HashMap::new(); // (binding_id, hotkey_string)

        loop {
            // Check for hotkey events (non-blocking)
            while let Some(event) = manager.try_recv() {
                if let Some((binding_id, hotkey_string)) = hotkey_to_binding.get(&event.id) {
                    debug!(
                        "handy-keys event: binding={}, hotkey={}, state={:?}",
                        binding_id, hotkey_string, event.state
                    );
                    let is_pressed = event.state == HotkeyState::Pressed;
                    handle_shortcut_event(&app, binding_id, hotkey_string, is_pressed);
                }
            }

            // Check for commands (non-blocking with timeout)
            match cmd_rx.recv_timeout(std::time::Duration::from_millis(10)) {
                Ok(cmd) => match cmd {
                    ManagerCommand::Register {
                        binding_id,
                        hotkey_string,
                        response,
                    } => {
                        let result = Self::do_register(
                            &manager,
                            &mut binding_to_hotkey,
                            &mut hotkey_to_binding,
                            &binding_id,
                            &hotkey_string,
                        );
                        let _ = response.send(result);
                    }
                    ManagerCommand::Unregister {
                        binding_id,
                        response,
                    } => {
                        let result = Self::do_unregister(
                            &manager,
                            &mut binding_to_hotkey,
                            &mut hotkey_to_binding,
                            &binding_id,
                        );
                        let _ = response.send(result);
                    }
                    ManagerCommand::Shutdown => {
                        info!("handy-keys manager thread shutting down");
                        break;
                    }
                },
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    // No command, continue
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    info!("Command channel disconnected, shutting down");
                    break;
                }
            }
        }

        info!("handy-keys manager thread stopped");
    }

    /// Register a hotkey
    fn do_register(
        manager: &HotkeyManager,
        binding_to_hotkey: &mut HashMap<String, HotkeyId>,
        hotkey_to_binding: &mut HashMap<HotkeyId, (String, String)>,
        binding_id: &str,
        hotkey_string: &str,
    ) -> Result<(), String> {
        let hotkey: Hotkey = hotkey_string
            .parse()
            .map_err(|e| format!("Failed to parse hotkey '{}': {}", hotkey_string, e))?;

        let id = manager
            .register(hotkey)
            .map_err(|e| format!("Failed to register hotkey: {}", e))?;

        binding_to_hotkey.insert(binding_id.to_string(), id);
        hotkey_to_binding.insert(id, (binding_id.to_string(), hotkey_string.to_string()));

        debug!(
            "Registered handy-keys shortcut: {} -> {:?}",
            binding_id, hotkey
        );
        Ok(())
    }

    /// Unregister a hotkey
    fn do_unregister(
        manager: &HotkeyManager,
        binding_to_hotkey: &mut HashMap<String, HotkeyId>,
        hotkey_to_binding: &mut HashMap<HotkeyId, (String, String)>,
        binding_id: &str,
    ) -> Result<(), String> {
        if let Some(id) = binding_to_hotkey.remove(binding_id) {
            manager
                .unregister(id)
                .map_err(|e| format!("Failed to unregister hotkey: {}", e))?;
            hotkey_to_binding.remove(&id);
            debug!("Unregistered handy-keys shortcut: {}", binding_id);
        }
        Ok(())
    }

    /// Register a shortcut binding
    pub fn register(&self, binding: &ShortcutBinding) -> Result<(), String> {
        let (tx, rx) = mpsc::channel();
        self.command_sender
            .lock()
            .map_err(|_| "Failed to lock command_sender")?
            .send(ManagerCommand::Register {
                binding_id: binding.id.clone(),
                hotkey_string: binding.current_binding.clone(),
                response: tx,
            })
            .map_err(|_| "Failed to send register command")?;

        rx.recv()
            .map_err(|_| "Failed to receive register response")?
    }

    /// Unregister a shortcut binding
    pub fn unregister(&self, binding: &ShortcutBinding) -> Result<(), String> {
        let (tx, rx) = mpsc::channel();
        self.command_sender
            .lock()
            .map_err(|_| "Failed to lock command_sender")?
            .send(ManagerCommand::Unregister {
                binding_id: binding.id.clone(),
                response: tx,
            })
            .map_err(|_| "Failed to send unregister command")?;

        rx.recv()
            .map_err(|_| "Failed to receive unregister response")?
    }

    fn start_recording(
        &self,
        webview: &Webview,
        on_key: Channel<HandyKeysEvent>,
    ) -> Result<(), String> {
        let window = webview.window();
        if webview.label() != "main"
            || window.label() != "main"
            || !window.is_focused().unwrap_or(false)
        {
            return Err("The settings window must be focused to record keys".into());
        }
        let mut recording = self
            .recording
            .lock()
            .map_err(|_| "Failed to lock recording")?;
        if recording.is_some() {
            return Err("Already recording".into());
        }

        let listener = KeyboardListener::new()
            .map_err(|e| format!("Failed to create keyboard listener: {e}"))?;
        // Existing shortcuts could fire or swallow the keys being recorded.
        super::suspend_all_shortcuts(webview.app_handle());

        let running = Arc::new(AtomicBool::new(true));
        *recording = Some(Arc::clone(&running));
        thread::spawn(move || {
            Self::recording_loop(window, listener, running, on_key);
        });

        debug!("Started handy-keys recording mode");
        Ok(())
    }

    fn recording_loop(
        window: tauri::Window,
        listener: KeyboardListener,
        running: Arc<AtomicBool>,
        on_key: Channel<HandyKeysEvent>,
    ) {
        while running.load(Ordering::SeqCst) {
            let Some(key_event) = listener.try_recv() else {
                thread::sleep(std::time::Duration::from_millis(10));
                continue;
            };
            let target = window.clone();
            let running = Arc::clone(&running);
            let on_key = on_key.clone();
            // Check focus and send in the same main-thread task. The channel is
            // bound to the invoking WebView, even if another WebView listens globally.
            if window
                .run_on_main_thread(move || {
                    Self::forward_recorded_key(&running, target.is_focused(), &on_key, key_event);
                })
                .is_err()
            {
                break;
            }
        }

        debug!("Recording loop ended");
    }

    fn forward_recorded_key(
        running: &AtomicBool,
        focused: tauri::Result<bool>,
        on_key: &Channel<HandyKeysEvent>,
        key_event: KeyEvent,
    ) {
        if !running.load(Ordering::SeqCst) || !focused.unwrap_or(false) {
            return;
        }
        let frontend_event = FrontendKeyEvent {
            modifiers: modifiers_to_strings(key_event.modifiers),
            key: key_event.key.map(|k| k.to_string().to_lowercase()),
            is_key_down: key_event.is_key_down,
            hotkey_string: key_event
                .as_hotkey()
                .map(|h| h.to_handy_string())
                .unwrap_or_default(),
        };
        if let Err(error) = on_key.send(HandyKeysEvent(frontend_event)) {
            error!("Failed to send recorded key event: {error}");
        }
    }

    fn stop_recording(&self, app: &AppHandle) -> Result<(), String> {
        let mut recording = self
            .recording
            .lock()
            .map_err(|_| "Failed to lock recording")?;
        if let Some(running) = recording.take() {
            running.store(false, Ordering::SeqCst);
            super::resume_all_shortcuts(app);
            debug!("Stopped handy-keys recording mode");
        }
        Ok(())
    }
}

impl Drop for HandyKeysState {
    fn drop(&mut self) {
        // Signal recording to stop
        if let Ok(Some(running)) = self.recording.get_mut() {
            running.store(false, Ordering::SeqCst);
        }

        // Send shutdown command
        if let Ok(sender) = self.command_sender.lock() {
            let _ = sender.send(ManagerCommand::Shutdown);
        }

        // Wait for the manager thread to finish
        if let Ok(mut handle) = self.thread_handle.lock() {
            if let Some(h) = handle.take() {
                let _ = h.join();
            }
        }
    }
}

/// Convert handy-keys Modifiers to a list of strings
fn modifiers_to_strings(modifiers: handy_keys::Modifiers) -> Vec<String> {
    let mut result = Vec::new();

    if modifiers.contains(handy_keys::Modifiers::CTRL) {
        result.push("ctrl".to_string());
    }
    if modifiers.contains(handy_keys::Modifiers::OPT) {
        #[cfg(target_os = "macos")]
        result.push("option".to_string());
        #[cfg(not(target_os = "macos"))]
        result.push("alt".to_string());
    }
    if modifiers.contains(handy_keys::Modifiers::SHIFT) {
        result.push("shift".to_string());
    }
    if modifiers.contains(handy_keys::Modifiers::CMD) {
        #[cfg(target_os = "macos")]
        result.push("command".to_string());
        #[cfg(not(target_os = "macos"))]
        result.push("super".to_string());
    }
    if modifiers.contains(handy_keys::Modifiers::FN) {
        result.push("fn".to_string());
    }

    result
}

/// Validate a shortcut string for the HandyKeys implementation.
/// HandyKeys is more permissive: allows modifier-only combos and the fn key.
pub fn validate_shortcut(raw: &str) -> Result<(), String> {
    if raw.trim().is_empty() {
        return Err("Shortcut cannot be empty".into());
    }
    // HandyKeys accepts modifier-only, key-only, and modifier+key combos
    // Just verify the string is parseable
    raw.parse::<Hotkey>()
        .map(|_| ())
        .map_err(|e| format!("Invalid shortcut for HandyKeys: {}", e))
}

/// Initialize handy-keys shortcuts
pub fn init_shortcuts(app: &AppHandle) -> Result<(), String> {
    let state = HandyKeysState::new(app.clone())?;

    let default_bindings = settings::get_default_settings().bindings;
    let user_settings = settings::load_or_create_app_settings(app);

    // Register all bindings except cancel (which is dynamic)
    for (id, default_binding) in default_bindings {
        if id == "cancel" {
            continue;
        }

        let binding = user_settings
            .bindings
            .get(&id)
            .cloned()
            .unwrap_or(default_binding);

        state.register(&binding)?;
    }

    app.manage(state);
    info!("handy-keys shortcuts initialized");
    Ok(())
}

/// Register a shortcut
pub fn register_shortcut(app: &AppHandle, binding: ShortcutBinding) -> Result<(), String> {
    let state = app
        .try_state::<HandyKeysState>()
        .ok_or("HandyKeysState not initialized")?;
    state.register(&binding)
}

/// Unregister a shortcut
pub fn unregister_shortcut(app: &AppHandle, binding: ShortcutBinding) -> Result<(), String> {
    let state = app
        .try_state::<HandyKeysState>()
        .ok_or("HandyKeysState not initialized")?;
    state.unregister(&binding)
}

/// Start key recording mode
#[tauri::command]
#[specta::specta]
pub fn start_handy_keys_recording(
    webview: Webview,
    on_key: Channel<HandyKeysEvent>,
) -> Result<(), String> {
    let app = webview.app_handle();
    let settings = get_settings(app);
    if settings.keyboard_implementation != settings::KeyboardImplementation::HandyKeys {
        return Err("handy-keys is not the active keyboard implementation".into());
    }

    // While Secure Input is active the tap receives no KeyDown/KeyUp, so the
    // recorder would silently capture just the modifier and overwrite the
    // binding with it (issue #1578). Refuse instead; the frontend maps this
    // marker to a localized explanation, and the noted impact makes the
    // warning banner appear with the full story.
    if crate::secure_input::is_enabled_now() {
        crate::secure_input::note_recorder_blocked(app);
        return Err("secure-input-active".into());
    }

    let state = app
        .try_state::<HandyKeysState>()
        .ok_or("HandyKeysState not initialized")?;

    state.start_recording(&webview, on_key)
}

/// Stop key recording mode
#[tauri::command]
#[specta::specta]
pub fn stop_handy_keys_recording(app: AppHandle) -> Result<(), String> {
    if let Some(state) = app.try_state::<HandyKeysState>() {
        state.stop_recording(&app)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use handy_keys::{Key, Modifiers};

    #[test]
    fn recorded_key_is_discarded_without_focus_or_after_stop() {
        let key_event = KeyEvent {
            modifiers: Modifiers::empty(),
            key: Some(Key::K),
            is_key_down: true,
            changed_modifier: None,
        };
        let channel = Channel::new(|_| panic!("Out-of-scope key reached the channel"));
        for (running, focused) in [
            (true, Ok(false)),
            (true, Err(tauri::Error::WindowNotFound)),
            (false, Ok(true)),
        ] {
            HandyKeysState::forward_recorded_key(
                &AtomicBool::new(running),
                focused,
                &channel,
                key_event.clone(),
            );
        }
    }

    #[test]
    fn focused_recording_delivers_modifier_press_and_release() {
        let (tx, rx) = mpsc::channel();
        let channel = Channel::new(move |body| {
            tx.send(body).unwrap();
            Ok(())
        });
        let running = AtomicBool::new(true);
        for modifier in [Modifiers::FN, Modifiers::SHIFT] {
            for is_key_down in [true, false] {
                let modifiers = if is_key_down {
                    modifier
                } else {
                    Modifiers::empty()
                };
                HandyKeysState::forward_recorded_key(
                    &running,
                    Ok(true),
                    &channel,
                    KeyEvent {
                        modifiers,
                        key: None,
                        is_key_down,
                        changed_modifier: Some(modifier),
                    },
                );
                let payload = rx
                    .try_recv()
                    .unwrap()
                    .deserialize::<serde_json::Value>()
                    .unwrap();
                assert_eq!(payload["is_key_down"], is_key_down);
                assert_eq!(
                    payload["modifiers"],
                    serde_json::json!(modifiers_to_strings(modifiers))
                );
                assert_eq!(payload["key"], serde_json::Value::Null);
                assert_eq!(
                    payload["hotkey_string"].as_str().unwrap().is_empty(),
                    !is_key_down
                );
            }
        }
    }
}
