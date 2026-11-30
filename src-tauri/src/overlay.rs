use crate::{notices::Notice, settings};
use serde::{Deserialize, Serialize};
use specta::Type;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tauri::{AppHandle, Manager};
use tauri_specta::Event;

const WIDTH: f64 = 520.0;
const HEIGHT: f64 = 280.0;

#[cfg(target_os = "macos")]
use tauri_nspanel::{tauri_panel, CollectionBehavior, PanelBuilder, PanelLevel, StyleMask};
#[cfg(target_os = "macos")]
tauri_panel! {
    panel!(RecordingOverlayPanel {
        config: { can_become_key_window: false, is_floating_panel: true }
    })
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, Type)]
#[serde(rename_all = "lowercase")]
pub enum OverlayPhase {
    #[default]
    Idle,
    Recording,
    Transcribing,
    Processing,
    Error,
}

#[derive(
    Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, Type, tauri_specta::Event,
)]
pub struct OverlayStatePayload {
    pub state: OverlayPhase,
    pub hands_free: bool,
    pub message: Option<String>,
}

impl OverlayStatePayload {
    fn next(&self, state: OverlayPhase, hands_free: bool, message: Option<String>) -> Self {
        Self {
            state,
            hands_free: hands_free && !matches!(state, OverlayPhase::Idle | OverlayPhase::Error),
            message: if state == OverlayPhase::Error {
                message
            } else {
                None
            },
        }
    }
}

#[derive(Clone, Copy, Default)]
struct HitRect {
    x: f64,
    y: f64,
    width: f64,
    height: f64,
}
impl HitRect {
    fn contains(self, x: f64, y: f64) -> bool {
        x >= self.x && y >= self.y && x < self.x + self.width && y < self.y + self.height
    }
}

#[derive(Default)]
struct Inner {
    payload: OverlayStatePayload,
    revision: u64,
    hit_rect: HitRect,
    position: Option<(f64, f64)>,
    visible: bool,
    ignoring: bool,
}
impl Inner {
    fn expire_error(&mut self, revision: u64) -> bool {
        if self.revision != revision || self.payload.state != OverlayPhase::Error {
            return false;
        }
        self.payload = self.payload.next(OverlayPhase::Idle, false, None);
        self.revision += 1;
        true
    }
}
#[derive(Default)]
pub struct OverlayState(Mutex<Inner>);
static IDLE_VISIBLE: AtomicBool = AtomicBool::new(true);
static SESSION_ACTIVE: AtomicBool = AtomicBool::new(false);
static RECORDING: AtomicBool = AtomicBool::new(false);
static LAST_LEVELS: AtomicU64 = AtomicU64::new(0);

#[tauri::command]
#[specta::specta]
pub fn get_overlay_state(app: AppHandle) -> OverlayStatePayload {
    app.state::<OverlayState>()
        .0
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .payload
        .clone()
}

#[tauri::command]
#[specta::specta]
pub fn overlay_set_hit_rect(
    app: AppHandle,
    x: f64,
    y: f64,
    width: f64,
    height: f64,
) -> Result<(), String> {
    if ![x, y, width, height].iter().all(|v| v.is_finite()) || width < 0.0 || height < 0.0 {
        return Err("操作領域が無効です".into());
    }
    app.state::<OverlayState>()
        .0
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .hit_rect = HitRect {
        x,
        y,
        width,
        height,
    };
    Ok(())
}

fn transition(
    app: &AppHandle,
    phase: OverlayPhase,
    hands_free: bool,
    message: Option<String>,
) -> u64 {
    let store = app.state::<OverlayState>();
    let mut inner = store.0.lock().unwrap_or_else(|e| e.into_inner());
    let next = inner.payload.next(phase, hands_free, message);
    // Also invalidate old error timers when a new session reaches the same phase.
    inner.revision += 1;
    if inner.payload != next {
        inner.payload = next;
        RECORDING.store(phase == OverlayPhase::Recording, Ordering::Release);
        SESSION_ACTIVE.store(
            matches!(
                phase,
                OverlayPhase::Recording | OverlayPhase::Transcribing | OverlayPhase::Processing
            ),
            Ordering::Release,
        );
        if let Err(e) = inner.payload.emit(app) {
            log::warn!("overlay-state: {e}");
        }
    }
    let revision = inner.revision;
    drop(inner);
    refresh_visibility(app);
    revision
}

pub fn show_recording_overlay(app: &AppHandle, hands_free: bool) {
    // The coordinator runs off the UI thread. Finish native placement before
    // opening the microphone; the polling loop never moves an active take.
    let handle = app.clone();
    let (tx, rx) = std::sync::mpsc::channel();
    if app
        .run_on_main_thread(move || {
            poll(&handle, true);
            let _ = tx.send(());
        })
        .is_ok()
    {
        let _ = rx.recv();
    }
    transition(app, OverlayPhase::Recording, hands_free, None);
}
pub fn show_transcribing_overlay(app: &AppHandle) {
    working(app, OverlayPhase::Transcribing);
}
pub fn show_processing_overlay(app: &AppHandle) {
    working(app, OverlayPhase::Processing);
}
fn working(app: &AppHandle, phase: OverlayPhase) {
    let hands_free = get_overlay_state(app.clone()).hands_free;
    transition(app, phase, hands_free, None);
}
pub fn hide_recording_overlay(app: &AppHandle) {
    transition(app, OverlayPhase::Idle, false, None);
}
pub fn is_session_showing() -> bool {
    SESSION_ACTIVE.load(Ordering::Acquire)
}

pub fn show_overlay_notice(app: &AppHandle, notice: &Notice) {
    let revision = transition(
        app,
        OverlayPhase::Error,
        false,
        Some(notice.code.tray_title().into()),
    );
    let handle = app.clone();
    tauri::async_runtime::spawn(async move {
        tokio::time::sleep(Duration::from_millis(2500)).await;
        let store = handle.state::<OverlayState>();
        let mut inner = store.0.lock().unwrap_or_else(|e| e.into_inner());
        if !inner.expire_error(revision) {
            return;
        }
        let _ = inner.payload.emit(&handle);
        drop(inner);
        refresh_visibility(&handle);
    });
}

pub fn set_hands_free(app: &AppHandle) {
    transition(app, OverlayPhase::Recording, true, None);
}
pub fn set_idle_visible(app: &AppHandle, visible: bool) {
    IDLE_VISIBLE.store(visible, Ordering::Relaxed);
    refresh_visibility(app);
}
pub fn refresh_visibility(app: &AppHandle) {
    let handle = app.clone();
    let _ = app.run_on_main_thread(move || poll(&handle, false));
}

// Returns panel origin and cursor in AppKit's global, bottom-up point space.
#[cfg(target_os = "macos")]
fn geometry() -> Option<((f64, f64), (f64, f64))> {
    use objc2::MainThreadMarker;
    use objc2_app_kit::{NSEvent, NSScreen};
    let mtm = MainThreadMarker::new()?;
    let cursor = NSEvent::mouseLocation();
    let screens = NSScreen::screens(mtm);
    let screen = screens
        .iter()
        .find(|screen| {
            let f = screen.frame();
            cursor.x >= f.origin.x
                && cursor.x < f.origin.x + f.size.width
                && cursor.y >= f.origin.y
                && cursor.y < f.origin.y + f.size.height
        })
        .or_else(|| screens.firstObject())?;
    let frame = screen.visibleFrame();
    Some((
        (
            frame.origin.x + (frame.size.width - WIDTH) / 2.0,
            frame.origin.y + 10.0,
        ),
        (cursor.x, cursor.y),
    ))
}

#[cfg(not(target_os = "macos"))]
fn geometry(app: &AppHandle) -> Option<((f64, f64), (f64, f64))> {
    let cursor = app.cursor_position().ok()?;
    let monitor = app.monitor_from_point(cursor.x, cursor.y).ok()??;
    let scale = monitor.scale_factor();
    let area = monitor.work_area();
    Some((
        (
            (area.position.x as f64 + area.size.width as f64 / 2.0) / scale - WIDTH / 2.0,
            (area.position.y as f64 + area.size.height as f64) / scale - HEIGHT - 10.0,
        ),
        (cursor.x / scale, cursor.y / scale),
    ))
}

fn poll(app: &AppHandle, force_move: bool) {
    let Some(window) = app.get_webview_window("recording_overlay") else {
        return;
    };
    let idle_visible = IDLE_VISIBLE.load(Ordering::Relaxed);
    let store = app.state::<OverlayState>();
    let mut inner = store.0.lock().unwrap_or_else(|e| e.into_inner());
    let visible = inner.payload.state != OverlayPhase::Idle || idle_visible;
    // Hidden panels need neither cursor hit testing nor native geometry work.
    if !visible && !force_move {
        if inner.visible {
            let _ = window.hide();
            inner.visible = false;
        }
        return;
    }
    #[cfg(target_os = "macos")]
    let geometry = geometry();
    #[cfg(not(target_os = "macos"))]
    let geometry = geometry(app);
    if let Some((position, cursor)) = geometry {
        if (force_move || inner.payload.state == OverlayPhase::Idle)
            && inner.position != Some(position)
        {
            #[cfg(target_os = "macos")]
            if let Ok(ptr) = window.ns_window() {
                // SAFETY: Tauri owns the NSWindow and this runs on the main thread.
                let native = unsafe { &*ptr.cast::<objc2_app_kit::NSWindow>() };
                native.setFrameOrigin(objc2_foundation::NSPoint::new(position.0, position.1));
            }
            #[cfg(not(target_os = "macos"))]
            let _ = window.set_position(tauri::LogicalPosition::new(position.0, position.1));
            inner.position = Some(position);
        }
        if let Some(origin) = inner.position {
            #[cfg(target_os = "macos")]
            let local = (cursor.0 - origin.0, origin.1 + HEIGHT - cursor.1);
            #[cfg(not(target_os = "macos"))]
            let local = (cursor.0 - origin.0, cursor.1 - origin.1);
            let ignoring = !inner.hit_rect.contains(local.0, local.1);
            if ignoring != inner.ignoring && window.set_ignore_cursor_events(ignoring).is_ok() {
                inner.ignoring = ignoring;
            }
        }
    }
    if visible && !inner.visible {
        let _ = window.show();
        inner.visible = true;
    }
}

pub fn create_recording_overlay(app: &AppHandle) {
    IDLE_VISIBLE.store(
        settings::get_settings(app).overlay_idle_visible,
        Ordering::Relaxed,
    );
    let navigation_policy = crate::webview_guard::navigation_policy(app);
    #[cfg(target_os = "macos")]
    let result = PanelBuilder::<_, RecordingOverlayPanel>::new(app, "recording_overlay")
        .url(tauri::WebviewUrl::App("src/overlay/index.html".into()))
        .title("録音")
        .level(PanelLevel::Status)
        .size(tauri::LogicalSize::new(WIDTH, HEIGHT).into())
        .has_shadow(false)
        .transparent(true)
        .no_activate(true)
        .corner_radius(0.0)
        .style_mask(StyleMask::empty().borderless().nonactivating_panel())
        .with_window(move |w| {
            w.resizable(false)
                .decorations(false)
                .transparent(true)
                .focusable(false)
                .visible(false)
                .on_navigation(navigation_policy)
                .on_new_window(|_, _| tauri::webview::NewWindowResponse::Deny)
        })
        .collection_behavior(
            CollectionBehavior::new()
                .can_join_all_spaces()
                .full_screen_auxiliary(),
        )
        .build()
        .map_err(anyhow::Error::from)
        .and_then(|panel| {
            panel.hide();
            let window = app
                .get_webview_window("recording_overlay")
                .ok_or_else(|| anyhow::anyhow!("Recording overlay WebView is unavailable"))?;
            // Defense in depth only: keep the recording bar if this fails.
            if let Err(error) = crate::webview_guard::deny_media_capture(&window) {
                log::error!("Failed to deny WebKit media capture in the recording bar: {error:#}");
            }
            Ok(())
        });
    #[cfg(not(target_os = "macos"))]
    let result = tauri::WebviewWindowBuilder::new(
        app,
        "recording_overlay",
        tauri::WebviewUrl::App("src/overlay/index.html".into()),
    )
    .inner_size(WIDTH, HEIGHT)
    .resizable(false)
    .decorations(false)
    .transparent(true)
    .shadow(false)
    .always_on_top(true)
    .skip_taskbar(true)
    .focused(false)
    .visible(false)
    .on_navigation(navigation_policy)
    .on_new_window(|_, _| tauri::webview::NewWindowResponse::Deny)
    .build()
    .map(|_| ());
    if let Err(e) = result {
        log::error!("Failed to create recording overlay: {e}");
        return;
    }
    let _ = get_overlay_state(app.clone()).emit(app);
    poll(app, false);
    let handle = app.clone();
    std::thread::spawn(move || loop {
        std::thread::sleep(Duration::from_millis(33));
        // At most one UI poll in flight, including while the event loop is busy.
        let (tx, rx) = std::sync::mpsc::channel();
        let app = handle.clone();
        if handle
            .run_on_main_thread(move || {
                poll(&app, false);
                let _ = tx.send(());
            })
            .is_err()
        {
            break;
        }
        if rx.recv().is_err() {
            break;
        }
    });
}

pub fn emit_levels(app: &AppHandle, levels: &[f32]) {
    if !RECORDING.load(Ordering::Acquire) {
        return;
    }
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;
    if now.saturating_sub(LAST_LEVELS.load(Ordering::Relaxed)) < 33 {
        return;
    }
    LAST_LEVELS.store(now, Ordering::Relaxed);
    let _ = MicLevel(levels.to_vec()).emit(app);
}

/// Sixteen input level buckets (0..1), about 30 per second while recording.
#[derive(Clone, Debug, Serialize, Deserialize, Type, tauri_specta::Event)]
pub struct MicLevel(pub Vec<f32>);

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lifecycle_resets_message_and_hands_free() {
        let idle = OverlayStatePayload::default();
        let recording = idle.next(OverlayPhase::Recording, true, None);
        assert!(recording.hands_free);
        let transcribing = recording.next(OverlayPhase::Transcribing, true, None);
        let processing = transcribing.next(OverlayPhase::Processing, true, None);
        let error = processing.next(OverlayPhase::Error, true, Some("認識に失敗しました".into()));
        assert!(!error.hands_free);
        assert!(error.message.is_some());
        assert_eq!(error.next(OverlayPhase::Idle, true, None), idle);
        assert_eq!(processing.next(OverlayPhase::Idle, false, None), idle);
    }
    #[test]
    fn error_expiry_cannot_hide_a_new_session_or_new_error() {
        let mut inner = Inner {
            revision: 1,
            ..Default::default()
        };
        inner.payload = inner.payload.next(
            OverlayPhase::Error,
            false,
            Some("録音に失敗しました".into()),
        );
        assert!(!inner.expire_error(0));
        inner.revision = 2;
        inner.payload = inner.payload.next(OverlayPhase::Recording, true, None);
        assert!(!inner.expire_error(1));
        assert_eq!(inner.payload.state, OverlayPhase::Recording);
        inner.payload = inner.payload.next(
            OverlayPhase::Error,
            false,
            Some("認識に失敗しました".into()),
        );
        inner.revision = 3;
        assert!(!inner.expire_error(1));
        assert!(inner.expire_error(3));
        assert_eq!(inner.payload, OverlayStatePayload::default());
    }
    #[test]
    fn hit_rect_uses_logical_top_left_coordinates() {
        let rect = HitRect {
            x: 40.0,
            y: 100.0,
            width: 440.0,
            height: 170.0,
        };
        assert!(rect.contains(40.0, 100.0));
        assert!(rect.contains(479.9, 269.9));
        assert!(!rect.contains(480.0, 150.0));
        assert!(!rect.contains(200.0, 99.9));
    }
}
