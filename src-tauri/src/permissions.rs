use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, specta::Type)]
#[serde(rename_all = "snake_case")]
pub enum MicrophoneStatus {
    Granted,
    Denied,
    Restricted,
    NotDetermined,
}

#[derive(Serialize, specta::Type)]
pub struct PermissionStatus {
    pub microphone: MicrophoneStatus,
    pub accessibility: bool,
}

/// Read both permissions without prompting, including during startup.
#[tauri::command]
#[specta::specta]
pub fn get_permission_status() -> PermissionStatus {
    PermissionStatus {
        microphone: microphone_status(),
        accessibility: accessibility_granted(),
    }
}

/// Read permission status without opening a system prompt at launch.
pub fn accessibility_granted() -> bool {
    #[cfg(target_os = "macos")]
    {
        #[link(name = "ApplicationServices", kind = "framework")]
        extern "C" {
            fn AXIsProcessTrusted() -> bool;
        }
        // SAFETY: AXIsProcessTrusted takes no arguments and does not prompt.
        unsafe { AXIsProcessTrusted() }
    }
    #[cfg(not(target_os = "macos"))]
    {
        true
    }
}

pub fn microphone_granted() -> bool {
    microphone_status() == MicrophoneStatus::Granted
}

fn microphone_status() -> MicrophoneStatus {
    #[cfg(target_os = "macos")]
    {
        use objc2::{class, msg_send};
        use objc2_foundation::NSString;
        #[link(name = "AVFoundation", kind = "framework")]
        extern "C" {}
        // SAFETY: AVCaptureDevice's class method returns AVAuthorizationStatus
        // (NSInteger); "soun" is AVMediaTypeAudio. Authorized is 3.
        let status: isize = unsafe {
            msg_send![class!(AVCaptureDevice), authorizationStatusForMediaType: &*NSString::from_str("soun")]
        };
        match status {
            3 => MicrophoneStatus::Granted,
            2 => MicrophoneStatus::Denied,
            1 => MicrophoneStatus::Restricted,
            _ => MicrophoneStatus::NotDetermined,
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        MicrophoneStatus::Granted
    }
}

/// Request once when undetermined; existing refusals must be changed in Settings.
#[tauri::command]
#[specta::specta]
pub fn request_microphone_access() -> Result<(), String> {
    #[cfg(target_os = "macos")]
    match microphone_status() {
        MicrophoneStatus::NotDetermined => {
            use block2::RcBlock;
            use objc2::{class, msg_send, runtime::Bool};
            use objc2_foundation::NSString;

            let completion = RcBlock::new(|granted: Bool| {
                log::info!("Microphone access request completed: {}", granted.as_bool());
            });
            // SAFETY: The callback uses Objective-C BOOL's ABI. AVFoundation
            // copies the block for asynchronous completion; nothing is borrowed.
            unsafe {
                let _: () = msg_send![class!(AVCaptureDevice),
                    requestAccessForMediaType: &*NSString::from_str("soun"),
                    completionHandler: &*completion];
            }
        }
        MicrophoneStatus::Denied | MicrophoneStatus::Restricted => {
            open_privacy_settings("Privacy_Microphone")?;
        }
        MicrophoneStatus::Granted => {}
    }
    Ok(())
}

/// Always open Settings as a stale signing identity may suppress the AX alert.
#[tauri::command]
#[specta::specta]
pub fn request_accessibility_access() -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        use objc2_foundation::{NSDictionary, NSNumber, NSString};
        use std::ffi::c_void;

        #[link(name = "ApplicationServices", kind = "framework")]
        extern "C" {
            static kAXTrustedCheckOptionPrompt: *const NSString;
            fn AXIsProcessTrustedWithOptions(options: *const c_void) -> bool;
        }
        // SAFETY: The constant is a CFString/NSString, and NSDictionary and
        // NSNumber(true) bridge to CFDictionary and kCFBooleanTrue respectively.
        unsafe {
            let options = NSDictionary::from_slices(
                &[&*kAXTrustedCheckOptionPrompt],
                &[&*NSNumber::new_bool(true)],
            );
            AXIsProcessTrustedWithOptions(&*options as *const _ as *const c_void);
        }
        open_privacy_settings("Privacy_Accessibility")?;
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn open_privacy_settings(pane: &str) -> Result<(), String> {
    let status = std::process::Command::new("open")
        .arg(format!(
            "x-apple.systempreferences:com.apple.settings.PrivacySecurity.extension?{pane}"
        ))
        .status()
        .map_err(|error| format!("システム設定を開けませんでした: {error}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("システム設定を開けませんでした: {status}"))
    }
}

/// Reveal the running bundle so it can be dragged into Accessibility settings.
#[tauri::command]
#[specta::specta]
pub fn reveal_app_in_finder() -> Result<(), String> {
    let executable = std::env::current_exe()
        .map_err(|error| format!("アプリの場所を確認できませんでした: {error}"))?;
    let bundle = executable
        .ancestors()
        .find(|path| path.is_dir() && path.extension().is_some_and(|ext| ext == "app"))
        .ok_or_else(|| "アプリバンドル（.app）から起動してください。".to_string())?;
    let status = std::process::Command::new("open")
        .arg("-R")
        .arg(bundle)
        .status()
        .map_err(|error| format!("Finder でアプリを表示できませんでした: {error}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("Finder でアプリを表示できませんでした: {status}"))
    }
}
