use tauri::{AppHandle, Url};

pub(crate) fn navigation_policy(app: &AppHandle) -> impl Fn(&Url) -> bool + Send + 'static {
    let dev_url = if cfg!(debug_assertions) && tauri::is_dev() {
        app.config().build.dev_url.clone()
    } else {
        None
    };
    move |url| is_allowed_navigation(url, dev_url.as_ref())
}

fn is_allowed_navigation(url: &Url, dev_url: Option<&Url>) -> bool {
    if !url.username().is_empty() || url.password().is_some() {
        return false;
    }
    match (url.scheme(), url.host_str(), url.port()) {
        // The URL crate treats custom schemes as opaque origins.
        ("tauri", Some("localhost"), None) => true,
        // Wry maps Tauri's custom protocol to HTTP on WebView2.
        #[cfg(target_os = "windows")]
        ("http", Some("tauri.localhost"), None) => true,
        _ => {
            matches!(url.scheme(), "http" | "https")
                && dev_url.is_some_and(|dev| url.origin() == dev.origin())
        }
    }
}

#[cfg(target_os = "macos")]
pub(crate) use media_capture::deny_media_capture;

#[cfg(target_os = "macos")]
mod media_capture {
    use anyhow::{ensure, Context, Result};
    use block2::Block;
    use objc2::{
        ffi, msg_send,
        rc::Retained,
        runtime::{AnyClass, AnyObject, Imp, Sel},
        sel, MainThreadMarker,
    };
    use tauri::WebviewWindow;

    pub(crate) fn deny_media_capture(window: &WebviewWindow) -> Result<()> {
        MainThreadMarker::new()
            .context("Media capture guard must be installed on the main thread")?;
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        // On the main thread with_webview runs inline, before WebKit handles page requests.
        window.with_webview(move |webview| {
            // SAFETY: Tauri provides the live WKWebView on the main thread.
            let webview = unsafe { &*webview.inner().cast::<AnyObject>() };
            let _ = tx.send(install(webview));
        })?;
        rx.try_recv().context("WKWebView was not available")?
    }

    fn install(webview: &AnyObject) -> Result<()> {
        let delegate: Retained<AnyObject> = unsafe {
            let delegate: Option<Retained<AnyObject>> = msg_send![webview, UIDelegate];
            delegate.context("WKWebView has no UI delegate")?
        };
        let selector = sel!(webView:requestMediaCapturePermissionForOrigin:initiatedByFrame:type:decisionHandler:);
        let class = delegate.class();
        // WebKit may have cached which optional methods the delegate implements.
        let method = class
            .instance_method(selector)
            .context("WKUIDelegate does not implement the media capture selector")?;
        // SAFETY: This is an optional instance method of the public WKUIDelegate
        // protocol. The replacement has its exact ABI and preserves all other methods.
        unsafe {
            let implementation = std::mem::transmute::<*const (), Imp>(deny as *const ());
            ffi::class_replaceMethod(
                (class as *const AnyClass).cast_mut(),
                selector,
                implementation,
                ffi::method_getTypeEncoding(method),
            );
            ensure!(
                class.instance_method(selector).is_some_and(|method| {
                    std::ptr::fn_addr_eq(method.implementation(), implementation)
                }),
                "Failed to install the media capture guard"
            );
        }
        Ok(())
    }

    unsafe extern "C-unwind" fn deny(
        _delegate: *mut AnyObject,
        _selector: Sel,
        _webview: *mut AnyObject,
        _origin: *mut AnyObject,
        _frame: *mut AnyObject,
        _capture_type: isize,
        decision_handler: &Block<dyn Fn(isize)>,
    ) {
        // WKPermissionDecisionDeny is 2, with NSInteger as its underlying type.
        decision_handler.call((2,));
    }

    #[cfg(test)]
    #[test]
    fn webkit_media_capture_is_denied() {
        use std::{cell::Cell, ptr::null_mut, rc::Rc};

        let result = Rc::new(Cell::new(None));
        let block = block2::RcBlock::new({
            let result = Rc::clone(&result);
            move |decision| {
                assert!(result.replace(Some(decision)).is_none());
            }
        });
        for capture_type in [0, 1, 2] {
            result.set(None);
            unsafe {
                deny(
                    null_mut(),
                    sel!(description),
                    null_mut(),
                    null_mut(),
                    null_mut(),
                    capture_type,
                    &block,
                );
            }
            assert_eq!(result.get(), Some(2));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn production_navigation_allows_only_app_origin() {
        for url in [
            "tauri://localhost/",
            "tauri://localhost/src/overlay/index.html",
        ] {
            assert!(
                is_allowed_navigation(&Url::parse(url).unwrap(), None),
                "{url}"
            );
        }
        for url in [
            "https://example.invalid/?q=private",
            "http://localhost:1420/",
            "tauri://localhost.example.invalid/",
            "tauri://localhost:1420/",
            "tauri://localhost@example.invalid/",
            "file:///tmp/index.html",
            "data:text/html,external",
        ] {
            assert!(
                !is_allowed_navigation(&Url::parse(url).unwrap(), None),
                "{url}"
            );
        }
    }

    #[test]
    fn debug_navigation_allows_only_the_configured_dev_origin_and_app_origin() {
        let dev_url = Url::parse("http://localhost:1420").unwrap();
        for url in [
            "http://localhost:1420/",
            "http://localhost:1420/src/overlay/index.html",
            "tauri://localhost/",
        ] {
            assert!(
                is_allowed_navigation(&Url::parse(url).unwrap(), Some(&dev_url)),
                "{url}"
            );
        }
        for url in [
            "https://localhost:1420/",
            "http://localhost:1421/",
            "http://127.0.0.1:1420/",
            "http://localhost:1420@example.invalid/",
            "blob:http://localhost:1420/id",
        ] {
            assert!(
                !is_allowed_navigation(&Url::parse(url).unwrap(), Some(&dev_url)),
                "{url}"
            );
        }
    }
}
