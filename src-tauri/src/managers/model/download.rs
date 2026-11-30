//! Resumable HTTPS transport and download integrity checks.

use super::{
    DownloadProgress, ModelManager, ModelVerificationCompleted, ModelVerificationStarted,
    VerifiedFileStamp,
};
use anyhow::Result;
use futures_util::StreamExt;
use log::info;
use reqwest::header::{LOCATION, RANGE};
use reqwest::{Client, Response, Url};
use sha2::{Digest, Sha256};
use std::collections::VecDeque;
#[cfg(not(unix))]
use std::fs;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::time::{Duration, Instant};
#[cfg(unix)]
use std::{
    ffi::CString,
    os::{
        fd::{AsRawFd, FromRawFd},
        unix::{
            ffi::OsStrExt,
            fs::{MetadataExt, OpenOptionsExt},
        },
    },
    sync::Arc,
};
use tauri_specta::Event;
use tokio_util::sync::CancellationToken;

/// Bound on connection setup for model downloads.
const HTTP_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);

/// Maximum idle time waiting for response headers or the next body chunk.
const DOWNLOAD_STALL_TIMEOUT: Duration = Duration::from_secs(60);

/// Throttle for progress events while bytes are flowing.
const PROGRESS_THROTTLE: Duration = Duration::from_millis(100);

/// Re-emit interval with no bytes arriving, so the rate decays instead of freezing.
const PROGRESS_TICK: Duration = Duration::from_secs(1);

const MAX_REDIRECTS: usize = 10;

/// Rate window for smoothing bursts without hiding a slowdown.
const RATE_WINDOW: Duration = Duration::from_secs(5);

/// No rate until bytes have flowed this long; shorter samples are burst noise.
const RATE_MIN_SPAN: Duration = Duration::from_secs(1);

/// Transfer rate over a trailing window, excluding resumed bytes and timed from
/// the first byte received (so connecting doesn't drag it down).
struct RateMeter {
    start_bytes: u64,
    /// `(when, cumulative bytes)`; the front is the window's anchor. Empty
    /// until the first sample past `start_bytes`.
    samples: VecDeque<(Instant, u64)>,
}

impl RateMeter {
    fn new(start_bytes: u64) -> Self {
        Self {
            start_bytes,
            samples: VecDeque::new(),
        }
    }

    /// Records the cumulative byte count at `now` and returns the rate in
    /// bytes/sec, or `None` until bytes have flowed for [`RATE_MIN_SPAN`].
    fn sample(&mut self, bytes: u64, now: Instant) -> Option<f64> {
        if self.samples.is_empty() && bytes <= self.start_bytes {
            return None;
        }
        self.samples.push_back((now, bytes));
        // Keep one sample at or before the window start as the anchor.
        while self.samples.len() > 2
            && now.saturating_duration_since(self.samples[1].0) >= RATE_WINDOW
        {
            self.samples.pop_front();
        }
        let (anchor_at, anchor_bytes) = self.samples[0];
        let span = now.saturating_duration_since(anchor_at);
        if span < RATE_MIN_SPAN {
            return None;
        }
        Some(bytes.saturating_sub(anchor_bytes) as f64 / span.as_secs_f64())
    }
}

/// Start offset of a `Content-Range: bytes <start>-<end>/<total>` header.
fn content_range_start(value: &str) -> Option<u64> {
    let range = value.trim().strip_prefix("bytes")?.trim_start();
    range.split('-').next()?.trim().parse().ok()
}

/// How a [`ModelManager::download_http_resumable`] call ended, cancellation
/// being an outcome (partial kept, no error surfaced) rather than a failure.
#[derive(Debug)]
pub(super) enum HttpDownloadOutcome {
    Completed,
    Cancelled,
}

/// Side-channel notifications from the resumable HTTP downloader, decoupled
/// from Tauri (the production wrapper maps them onto app events) so the
/// transport logic is testable without an `AppHandle`.
enum HttpDownloadEvent<'a> {
    Progress(&'a DownloadProgress),
    VerificationStarted,
    VerificationCompleted,
}

struct MirrorClient {
    client: Client,
    allow_url: fn(&Url) -> bool,
}

impl MirrorClient {
    fn new() -> Result<Self> {
        Ok(Self {
            client: Client::builder()
                .connect_timeout(HTTP_CONNECT_TIMEOUT)
                .redirect(reqwest::redirect::Policy::none())
                .build()?,
            allow_url: |url| url.scheme() == "https",
        })
    }

    fn mirror_request(&self, url: Url, resume_from: u64) -> Result<reqwest::RequestBuilder> {
        anyhow::ensure!(
            (self.allow_url)(&url),
            "モデルの取得先には HTTPS が必要です。"
        );
        anyhow::ensure!(
            url.username().is_empty() && url.password().is_none(),
            "モデルの取得先 URL に認証情報が含まれています。"
        );
        let mut request = self.client.get(url);
        if resume_from > 0 {
            request = request.header(RANGE, format!("bytes={resume_from}-"));
        }
        Ok(request)
    }

    async fn get(&self, mut url: Url, resume_from: u64) -> Result<Response> {
        for hop in 0..=MAX_REDIRECTS {
            let request = self.mirror_request(url.clone(), resume_from)?;
            let response = tokio::time::timeout(DOWNLOAD_STALL_TIMEOUT, request.send())
                .await
                .map_err(|_| {
                    anyhow::anyhow!("no response within {}s", DOWNLOAD_STALL_TIMEOUT.as_secs())
                })?
                .map_err(reqwest::Error::without_url)?;
            if !response.status().is_redirection() {
                return Ok(response);
            }
            anyhow::ensure!(
                hop < MAX_REDIRECTS,
                "モデルの取得先の転送回数が上限を超えました。"
            );
            let location = response
                .headers()
                .get(LOCATION)
                .and_then(|value| value.to_str().ok())
                .ok_or_else(|| anyhow::anyhow!("モデルの転送先 URL を取得できません。"))?;
            url = url
                .join(location)
                .map_err(|_| anyhow::anyhow!("モデルの転送先 URL が無効です。"))?;
        }
        unreachable!("the redirect limit is checked on the last hop")
    }
}

/// On Unix, keep all mutations relative to an open directory so swapping
/// the model directory for a symlink cannot redirect an in-flight download.
#[derive(Clone)]
pub(super) struct PartialPath {
    #[cfg(unix)]
    directory: Arc<File>,
    #[cfg(unix)]
    name: CString,
    #[cfg(not(unix))]
    path: std::path::PathBuf,
}

impl PartialPath {
    pub(super) fn new(path: &Path) -> Result<Self> {
        #[cfg(unix)]
        {
            let directory = OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
                .open(
                    path.parent()
                        .ok_or_else(|| anyhow::anyhow!("Missing models directory"))?,
                )?;
            let name = path
                .file_name()
                .ok_or_else(|| anyhow::anyhow!("Missing partial filename"))?;
            Ok(Self {
                directory: Arc::new(directory),
                name: CString::new(name.as_bytes())?,
            })
        }
        #[cfg(not(unix))]
        {
            Ok(Self {
                path: path.to_path_buf(),
            })
        }
    }

    fn open(&self, create: bool) -> Result<File> {
        #[cfg(unix)]
        let file = {
            let flags = libc::O_RDWR | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC;
            let flags = if create {
                flags | libc::O_CREAT | libc::O_EXCL
            } else {
                flags
            };
            // The directory fd and the NUL-terminated basename stay live
            // through the call. A successful fd is owned by the returned File.
            let fd = unsafe {
                libc::openat(
                    self.directory.as_raw_fd(),
                    self.name.as_ptr(),
                    flags,
                    0o666 as libc::c_int,
                )
            };
            if fd < 0 {
                return Err(io::Error::last_os_error().into());
            }
            unsafe { File::from_raw_fd(fd) }
        };
        #[cfg(not(unix))]
        let file = {
            let mut options = OpenOptions::new();
            options.read(true).write(true).create_new(create);
            #[cfg(windows)]
            {
                use std::os::windows::fs::OpenOptionsExt;
                // FILE_FLAG_OPEN_REPARSE_POINT
                options.custom_flags(0x0020_0000);
            }
            options.open(&self.path)?
        };

        let metadata = file.metadata()?;
        anyhow::ensure!(
            metadata.is_file(),
            "モデルの部分ファイルを通常ファイルとして開けません。"
        );
        #[cfg(unix)]
        anyhow::ensure!(
            metadata.nlink() == 1,
            "モデルの部分ファイルに別名のリンクがあります。"
        );
        Ok(file)
    }

    fn remove(&self) -> io::Result<()> {
        #[cfg(unix)]
        {
            // unlinkat removes the directory entry, including a symlink itself.
            let status =
                unsafe { libc::unlinkat(self.directory.as_raw_fd(), self.name.as_ptr(), 0) };
            if status != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }
        #[cfg(not(unix))]
        {
            fs::remove_file(&self.path)
        }
    }

    pub(super) fn rename_to(&self, filename: &str) -> Result<()> {
        anyhow::ensure!(
            Path::new(filename).file_name() == Some(std::ffi::OsStr::new(filename)),
            "Invalid model filename"
        );
        #[cfg(unix)]
        {
            let name = CString::new(filename)?;
            let directory = self.directory.as_raw_fd();
            // Both basenames are resolved against the same open directory.
            let status =
                unsafe { libc::renameat(directory, self.name.as_ptr(), directory, name.as_ptr()) };
            if status != 0 {
                return Err(io::Error::last_os_error().into());
            }
        }
        #[cfg(not(unix))]
        fs::rename(&self.path, self.path.with_file_name(filename))?;
        Ok(())
    }
}

/// Computes the SHA256 hex digest of an open file in 64KB chunks.
pub(super) fn compute_sha256(file: &mut File) -> Result<String> {
    file.seek(SeekFrom::Start(0))?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 65536];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

impl ModelManager {
    /// Verify the file handle used for the transfer. On failure, remove the
    /// partial directory entry itself, even if it was replaced by a symlink.
    fn verify_sha256(
        path: &PartialPath,
        file: &mut File,
        expected_sha256: Option<&str>,
        model_id: &str,
    ) -> Result<()> {
        let mut verify = || -> Result<()> {
            let before = VerifiedFileStamp::from_metadata(&file.metadata()?)?;
            if let Some(expected) = expected_sha256 {
                anyhow::ensure!(
                    compute_sha256(file)? == expected,
                    "Download verification failed for model {model_id}: file is corrupt. Please retry."
                );
                info!("SHA256 verified for model {model_id}");
            }
            anyhow::ensure!(
                before == VerifiedFileStamp::from_metadata(&file.metadata()?)?
                    && before == VerifiedFileStamp::from_metadata(&path.open(false)?.metadata()?)?,
                "モデルの部分ファイルが検証中に変更されました。"
            );
            Ok(())
        };
        let result = verify();
        if result.is_err() {
            let _ = path.remove();
        }
        result
    }

    async fn verify_file_with_events(
        model_id: &str,
        path: &PartialPath,
        mut file: File,
        expected_sha256: Option<&str>,
        emit: &(dyn Fn(HttpDownloadEvent<'_>) + Send + Sync),
    ) -> Result<()> {
        emit(HttpDownloadEvent::VerificationStarted);
        let path = path.clone();
        let expected = expected_sha256.map(str::to_string);
        let id = model_id.to_string();
        tokio::task::spawn_blocking(move || {
            Self::verify_sha256(&path, &mut file, expected.as_deref(), &id)
        })
        .await
        .map_err(|e| anyhow::anyhow!("SHA256 task panicked: {}", e))??;
        emit(HttpDownloadEvent::VerificationCompleted);
        Ok(())
    }

    /// [`Self::download_http_resumable_with_events`] wired to the Tauri event
    /// bus — the production entry point.
    pub(super) async fn download_http_resumable(
        &self,
        model_id: &str,
        url: &str,
        partial_path: &PartialPath,
        expected_size: Option<u64>,
        expected_sha256: Option<&str>,
        cancel_token: &CancellationToken,
    ) -> Result<HttpDownloadOutcome> {
        let app_handle = self.app_handle.clone();
        let client = MirrorClient::new()?;
        Self::download_http_resumable_with_events(
            &client,
            model_id,
            url,
            partial_path,
            expected_size,
            expected_sha256,
            cancel_token,
            &move |event| {
                let _ = match event {
                    HttpDownloadEvent::Progress(progress) => progress.emit(&app_handle),
                    HttpDownloadEvent::VerificationStarted => {
                        ModelVerificationStarted(model_id.to_string()).emit(&app_handle)
                    }
                    HttpDownloadEvent::VerificationCompleted => {
                        ModelVerificationCompleted(model_id.to_string()).emit(&app_handle)
                    }
                };
            },
        )
        .await
    }

    /// The resumable HTTP fallback downloader: fetch `url` into `partial_path`, resuming what's
    /// already there, and leave verified bytes in `partial_path` on success —
    /// finalizing (rename / extract) is the caller's job. Takes progress and
    /// verification notifications as a callback instead of touching Tauri, so
    /// the failure-mode behavior below is exercised by tests against a local
    /// socket server.
    ///
    /// Robustness properties, in the order the failure modes appear:
    /// - a partial already at the expected size (crash between completion and
    ///   finalize) is verified and accepted instead of asking the server for
    ///   `Range: bytes=<EOF>-` and looping on 416 forever; an oversized one is
    ///   deleted; a live 416 finishes the partial only when a hash can prove
    ///   it, and otherwise clears it
    /// - connection setup and every body chunk are bounded by
    ///   [`HTTP_CONNECT_TIMEOUT`] / [`DOWNLOAD_STALL_TIMEOUT`] and race the
    ///   cancel token, so a wedged transfer can neither hang the download
    ///   forever nor ignore a cancel
    /// - a 200 to a Range request (server ignored it) restarts from zero
    ///   rather than appending the whole file to the partial; a 206 must start
    ///   exactly at our offset or the partial is discarded
    /// - a server claiming or sending more than the expected size is cut off
    ///   at the first excess byte, not trusted until it closes the stream
    /// - the final bytes are checked against `expected_size` (catalog, or
    ///   content-length when unknown) and `expected_sha256` before returning
    async fn download_http_resumable_with_events(
        client: &MirrorClient,
        model_id: &str,
        url: &str,
        partial_path: &PartialPath,
        expected_size: Option<u64>,
        expected_sha256: Option<&str>,
        cancel_token: &CancellationToken,
        emit: &(dyn Fn(HttpDownloadEvent<'_>) + Send + Sync),
    ) -> Result<HttpDownloadOutcome> {
        let mut partial = match partial_path.open(false) {
            Ok(file) => Some(file),
            Err(e)
                if e.downcast_ref::<io::Error>()
                    .is_some_and(|e| e.kind() == io::ErrorKind::NotFound) =>
            {
                None
            }
            Err(e) => return Err(e),
        };
        let mut resume_from = match &partial {
            Some(file) => file.metadata()?.len(),
            None => 0,
        };

        if let Some(expected) = expected_size {
            if resume_from > expected {
                partial_path.remove()?;
                partial = None;
                resume_from = 0;
            } else if let Some(file) = partial.take_if(|_| resume_from == expected && expected > 0)
            {
                info!("Partial download of {model_id} is already full-size; verifying");
                Self::verify_file_with_events(model_id, partial_path, file, expected_sha256, emit)
                    .await?;
                return Ok(HttpDownloadOutcome::Completed);
            }
        }

        info!("Downloading {model_id} from byte {resume_from}");
        let url = Url::parse(url)?;
        let response = tokio::select! {
            r = client.get(url, resume_from) => r?,
            _ = cancel_token.cancelled() => return Ok(HttpDownloadOutcome::Cancelled),
        };

        // 416 to our Range request means its start is at or past the object's
        // end. With a catalog size in hand that can only mean the server's
        // object is *smaller* than expected (a full-size partial never issues
        // a request — handled above), and with no hash there is no trusted
        // signal to bless the partial: both restart clean. Only a hash can
        // genuinely finish a partial here. Without a Range in flight a 416 is
        // just a broken server, which the generic status check below rejects.
        if resume_from > 0 && response.status() == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
            if expected_size.is_some() || expected_sha256.is_none() {
                let _ = partial_path.remove();
                return Err(anyhow::anyhow!(
                    "server object ends before the expected size (HTTP 416)"
                ));
            }
            let file = partial.expect("a nonzero offset requires an open partial");
            Self::verify_file_with_events(model_id, partial_path, file, expected_sha256, emit)
                .await?;
            return Ok(HttpDownloadOutcome::Completed);
        }
        // A 200 to a Range request means the server ignored it and is sending
        // the whole file; appending it to the partial would corrupt the model.
        if resume_from > 0 && response.status() == reqwest::StatusCode::OK {
            resume_from = 0;
        }
        if !response.status().is_success() {
            return Err(anyhow::anyhow!(
                "server returned HTTP {}",
                response.status()
            ));
        }
        // On a 206, trust but verify the offset: a reply starting anywhere but
        // exactly our partial's end would silently corrupt the file on append.
        if resume_from > 0 && response.status() == reqwest::StatusCode::PARTIAL_CONTENT {
            let starts_at = response
                .headers()
                .get(reqwest::header::CONTENT_RANGE)
                .and_then(|v| v.to_str().ok())
                .and_then(content_range_start);
            if starts_at != Some(resume_from) {
                let _ = partial_path.remove();
                return Err(anyhow::anyhow!(
                    "server returned Content-Range starting at {:?}, expected {}",
                    starts_at,
                    resume_from
                ));
            }
        }
        // When the catalog pins the size, a server advertising a different
        // total is already misbehaving — reject before writing anything.
        if let (Some(expected), Some(len)) = (expected_size, response.content_length()) {
            if resume_from.checked_add(len) != Some(expected) {
                return Err(anyhow::anyhow!(
                    "server advertises {} bytes, expected {}",
                    resume_from.saturating_add(len),
                    expected
                ));
            }
        }

        let known_total = expected_size.or_else(|| {
            response
                .content_length()
                .and_then(|l| resume_from.checked_add(l))
        });
        let total_size = known_total.unwrap_or(0);
        let mut downloaded = resume_from;
        let mut file = match partial {
            Some(file) => file,
            None => partial_path.open(true)?,
        };
        if resume_from == 0 {
            file.set_len(0)?;
        }
        file.seek(SeekFrom::Start(resume_from))?;

        let emit_progress = |downloaded: u64, bytes_per_sec: Option<f64>| {
            emit(HttpDownloadEvent::Progress(&DownloadProgress {
                model_id: model_id.to_string(),
                downloaded,
                total: total_size,
                percentage: if total_size > 0 {
                    (downloaded as f64 / total_size as f64) * 100.0
                } else {
                    0.0
                },
                bytes_per_sec,
            }));
        };
        // Seeded at the resume offset (after any 200-restart reset above), so
        // only bytes from this response count toward the rate.
        let mut rate = RateMeter::new(downloaded);
        emit_progress(downloaded, None);

        let mut last_emit = Instant::now();
        // A deadline rather than a per-poll timeout: the tick arm below
        // restarts the select every second, which must not reset the clock.
        let mut stall_deadline = tokio::time::Instant::now() + DOWNLOAD_STALL_TIMEOUT;
        let mut tick =
            tokio::time::interval_at(tokio::time::Instant::now() + PROGRESS_TICK, PROGRESS_TICK);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let mut stream = response.bytes_stream();
        loop {
            let chunk = tokio::select! {
                c = tokio::time::timeout_at(stall_deadline, stream.next()) => match c {
                    // Stalled mid-body: keep the partial for resume.
                    Err(_) => return Err(anyhow::anyhow!(
                        "transfer stalled: no data for {}s",
                        DOWNLOAD_STALL_TIMEOUT.as_secs()
                    )),
                    Ok(None) => break,
                    Ok(Some(chunk)) => chunk.map_err(reqwest::Error::without_url)?,
                },
                _ = cancel_token.cancelled() => {
                    // Keep the partial for resume; caller handles state cleanup.
                    return Ok(HttpDownloadOutcome::Cancelled);
                }
                _ = tick.tick() => {
                    if last_emit.elapsed() >= PROGRESS_TICK {
                        let now = Instant::now();
                        emit_progress(downloaded, rate.sample(downloaded, now));
                        last_emit = now;
                    }
                    continue;
                }
            };
            stall_deadline = tokio::time::Instant::now() + DOWNLOAD_STALL_TIMEOUT;
            // An untrusted server must not be able to fill the disk: cut the
            // transfer at the first byte past the known total instead of
            // trusting it to eventually close the stream. Everything written
            // so far is tainted by a provably-misbehaving server — clear it.
            if let Some(cap) = known_total {
                if chunk.len() as u64 > cap.saturating_sub(downloaded) {
                    drop(file);
                    let _ = partial_path.remove();
                    return Err(anyhow::anyhow!(
                        "server sent more than the expected {} bytes",
                        cap
                    ));
                }
            }
            file.write_all(&chunk)?;
            downloaded += chunk.len() as u64;
            if last_emit.elapsed() >= PROGRESS_THROTTLE {
                let now = Instant::now();
                emit_progress(downloaded, rate.sample(downloaded, now));
                last_emit = now;
            }
        }
        file.flush()?;
        emit_progress(downloaded, rate.sample(downloaded, Instant::now()));

        if let Some(expected) = known_total {
            let actual = file.metadata()?.len();
            if actual != expected {
                let _ = partial_path.remove();
                return Err(anyhow::anyhow!(
                    "download incomplete: expected {} bytes, got {}",
                    expected,
                    actual
                ));
            }
        }

        // The catalog hash is the trust anchor: for a mirror (an untrusted
        // host) this verification is what makes the fallback safe at all.
        Self::verify_file_with_events(model_id, partial_path, file, expected_sha256, emit).await?;
        Ok(HttpDownloadOutcome::Completed)
    }
}

#[cfg(test)]
mod tests;
