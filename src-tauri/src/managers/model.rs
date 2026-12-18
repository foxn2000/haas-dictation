use super::model_capabilities::{
    CapabilityProbe, CapabilityProber, Compatibility, GgufHeaderProber,
};
use crate::catalog;
use crate::settings::get_settings;
use anyhow::Result;
use log::{error, info, warn};
use serde::{Deserialize, Serialize};
use specta::Type;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tauri::AppHandle;
use tauri_specta::Event;
use tokio_util::sync::CancellationToken;

mod download;
mod speaker;

use download::{HttpDownloadOutcome, PartialPath};

/// Where a model comes from and how Handy obtains it — the routing discriminant
/// for downloading and on-disk resolution.
#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub enum ModelSource {
    /// Legacy IPC variant; never registered or downloaded in this fork.
    Url {
        url: String,
        /// Expected SHA-256 for integrity verification; `None` skips it.
        sha256: Option<String>,
    },
    /// A file inside a Hugging Face Hub repo, fetched via hf-hub into the shared
    /// HF cache (so other tools reuse it). The file within the repo is
    /// [`ModelInfo::filename`].
    HuggingFace { repo_id: String, revision: String },
    /// Legacy IPC variant; arbitrary local models are not registered.
    Local,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct ModelInfo {
    pub id: String,
    pub name: String,
    pub description: String,
    pub filename: String,
    pub source: ModelSource,
    pub size_mb: u64,
    pub is_downloaded: bool,
    /// Absolute path to the downloaded model file, if present.
    pub path: Option<String>,
    pub is_downloading: bool,
    pub partial_size: u64,
    pub accuracy_score: f32,        // 0.0 to 1.0, higher is more accurate
    pub speed_score: f32,           // 0.0 to 1.0, higher is faster
    pub supports_translation: bool, // Whether the model supports translating to English
    pub is_recommended: bool,       // Whether this is the recommended model for new users
    pub supported_languages: Vec<String>, // Languages this model can transcribe
    pub supports_language_selection: bool, // Whether the user can explicitly pick a language
    pub is_custom: bool,            // Whether this is a user-provided custom model
    pub supports_streaming: bool,   // Whether this model supports live streaming preview
    pub supports_language_detection: bool, // Whether the model can auto-detect language (gates the "Auto" option)
    pub quants: Vec<ModelQuantInfo>,
    pub default_quant: Option<String>,
    pub selected_quant: Option<String>,
    pub downloading_quant: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct ModelQuantInfo {
    pub quant: String,
    pub size_bytes: u64,
    pub is_downloaded: bool,
}

const CHINESE_LANGUAGE_CODE: &str = "zh";

fn recognition_language(language: &str) -> &str {
    match language {
        "zh-Hans" | "zh-Hant" => CHINESE_LANGUAGE_CODE,
        other => other,
    }
}
fn canonicalize_supported_languages(languages: Vec<String>) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut canonical = Vec::with_capacity(languages.len());

    for language in languages {
        let language = recognition_language(&language).to_string();
        if seen.insert(language.clone()) {
            canonical.push(language);
        }
    }

    canonical
}

/// One downloadable quantization of a catalog model. (Its sha256, the trust
/// anchor for mirror downloads, stays in the catalog: see
/// `catalog::mirror_fallbacks`.)
#[derive(Debug, Clone)]
pub struct QuantFile {
    pub filename: String,
    pub quant: String,
    pub size_bytes: u64,
}

/// Pick the default quant among `files`: the one whose `quant` matches
/// `default_quant`, else the first file. The single source of the "which file do
/// we surface" rule used by [`ModelDescriptor::default_file`].
pub(crate) fn default_quant_file<'a>(
    files: &'a [QuantFile],
    default_quant: Option<&str>,
) -> Option<&'a QuantFile> {
    files
        .iter()
        .find(|f| Some(f.quant.as_str()) == default_quant)
        .or_else(|| files.first())
}

/// Live, on-disk status — the half of [`ModelInfo`] that isn't part of the
/// static spec. Kept separate so a descriptor stays purely descriptive and
/// status can be recomputed without rebuilding it.
#[derive(Debug, Clone, Default)]
pub struct DiskStatus {
    pub is_downloaded: bool,
    pub is_downloading: bool,
    pub partial_size: u64,
}

/// The spec of a bundled catalog model: everything in `catalog.json` normalised
/// into one shape, rendered into the frontend-facing [`ModelInfo`] via
/// [`ModelDescriptor::to_model_info`] by combining it with a [`DiskStatus`].
#[derive(Debug, Clone)]
pub struct ModelDescriptor {
    pub id: String,
    pub source: ModelSource,
    pub name: String,
    pub description: String,
    pub caps: CapabilityProbe,
    pub files: Vec<QuantFile>,
    pub default_quant: Option<String>,
    pub speed_score: f32,
    pub accuracy_score: f32,
    /// Whether onboarding marks this catalog model as recommended.
    pub recommended: bool,
}

impl ModelDescriptor {
    /// The quant we surface for download/size: the declared default, else the
    /// first file.
    pub(crate) fn default_file(&self) -> Option<&QuantFile> {
        default_quant_file(&self.files, self.default_quant.as_deref())
    }

    /// Render the frontend-facing [`ModelInfo`] by combining this spec with live
    /// disk `status`.
    pub(crate) fn selected_file(&self, quant: Option<&str>) -> Option<&QuantFile> {
        self.files
            .iter()
            .find(|file| Some(file.quant.as_str()) == quant)
            .or_else(|| self.default_file())
    }

    pub fn to_model_info(&self, status: &DiskStatus, quant: Option<&str>) -> ModelInfo {
        self.render_model_info(self.selected_file(quant), status)
    }

    pub(crate) fn model_info_on_disk(&self, models_dir: &Path, quant: Option<&str>) -> ModelInfo {
        let mut info = self.to_model_info(&DiskStatus::default(), quant);
        for (file, quant) in self.files.iter().zip(&mut info.quants) {
            let path = file_path_in(&self.source, &file.filename, models_dir);
            quant.is_downloaded = path.is_some();
            if file.quant == info.selected_quant.as_deref().unwrap_or_default() {
                info.is_downloaded = quant.is_downloaded;
                info.path = path
                    .and_then(|path| path.canonicalize().ok())
                    .map(|path| path.to_string_lossy().into_owned());
                info.partial_size = models_dir
                    .join(format!("{}.partial", file.filename))
                    .metadata()
                    .map(|m| m.len())
                    .unwrap_or(0);
            }
        }
        info
    }

    fn render_model_info(&self, file: Option<&QuantFile>, status: &DiskStatus) -> ModelInfo {
        let languages =
            canonicalize_supported_languages(self.caps.languages.clone().unwrap_or_default());
        ModelInfo {
            id: self.id.clone(),
            name: self.name.clone(),
            description: self.description.clone(),
            filename: file.map(|f| f.filename.clone()).unwrap_or_default(),
            source: self.source.clone(),
            size_mb: file.map(|f| f.size_bytes / (1024 * 1024)).unwrap_or(0),
            is_downloaded: status.is_downloaded,
            path: None,
            is_downloading: status.is_downloading,
            partial_size: status.partial_size,
            accuracy_score: self.accuracy_score,
            speed_score: self.speed_score,
            supports_translation: self.caps.supports_translation.unwrap_or(false),
            is_recommended: self.recommended,
            supports_language_selection: languages.len() > 1,
            supported_languages: languages,
            // Only the bundled Haas model can be registered.
            is_custom: false,
            supports_streaming: self.caps.supports_streaming.unwrap_or(false),
            supports_language_detection: self.caps.supports_language_detect.unwrap_or(false),
            quants: self
                .files
                .iter()
                .map(|quant| ModelQuantInfo {
                    quant: quant.quant.clone(),
                    size_bytes: quant.size_bytes,
                    is_downloaded: status.is_downloaded
                        && file.is_some_and(|selected| selected.quant == quant.quant),
                })
                .collect(),
            default_quant: self.default_file().map(|file| file.quant.clone()),
            selected_quant: file.map(|file| file.quant.clone()),
            downloading_quant: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Type, tauri_specta::Event)]
pub struct ModelDownloadProgress {
    pub model_id: String,
    pub downloaded: u64,
    pub total: u64,
    pub percentage: f64,
    /// Measured over a trailing window of this transfer only (bytes resumed
    /// from disk excluded); `None` until there is enough to measure.
    pub bytes_per_sec: Option<f64>,
}

// Keep the transport helpers using their existing progress payload name.
type DownloadProgress = ModelDownloadProgress;

#[derive(Debug, Clone, Serialize, Deserialize, Type, tauri_specta::Event)]
pub struct ModelDownloadComplete(pub String);

#[derive(Debug, Clone, Serialize, Deserialize, Type, tauri_specta::Event)]
pub struct ModelDownloadCancelled(pub String);

#[derive(Debug, Clone, Serialize, Deserialize, Type, tauri_specta::Event)]
pub struct ModelDeleted(pub String);

#[derive(Debug, Clone, Serialize, Deserialize, Type, tauri_specta::Event)]
pub struct ModelVerificationStarted(pub String);

#[derive(Debug, Clone, Serialize, Deserialize, Type, tauri_specta::Event)]
pub struct ModelVerificationCompleted(pub String);

#[derive(Debug, Clone, Serialize, Deserialize, Type, tauri_specta::Event)]
pub struct ModelDownloadFailed {
    pub model_id: String,
    pub error: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type, tauri_specta::Event)]
pub struct ModelsUpdated;

fn hf_caches() -> Vec<PathBuf> {
    let default_home = || {
        dirs::home_dir()
            .expect("Cache directory cannot be found")
            .join(".cache/huggingface")
    };
    let current = std::env::var("HF_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| default_home())
        .join("hub");
    let mut caches = vec![current.clone()];

    if crate::portable::is_portable() {
        let legacy = crate::portable::previous_hf_home()
            .cloned()
            .unwrap_or_else(default_home)
            .join("hub");
        if legacy != current {
            caches.push(legacy);
        }
    }

    caches
}

fn hf_cached_path(repo_id: &str, revision: &str, filename: &str) -> Option<PathBuf> {
    hf_cached_path_in(&hf_caches(), repo_id, revision, filename)
}

/// Only reuse the catalog's immutable revision, never main or other snapshots.
fn hf_cached_paths_in(
    caches: &[PathBuf],
    repo_id: &str,
    revision: &str,
    filename: &str,
) -> Vec<PathBuf> {
    caches
        .iter()
        .map(|cache| {
            cache
                .join(format!("models--{}", repo_id.replace('/', "--")))
                .join("snapshots")
                .join(revision)
                .join(filename)
        })
        .collect()
}

fn hf_cached_path_in(
    caches: &[PathBuf],
    repo_id: &str,
    revision: &str,
    filename: &str,
) -> Option<PathBuf> {
    hf_cached_paths_in(caches, repo_id, revision, filename)
        .into_iter()
        .find(|p| p.is_file())
}

fn hf_repo_dir(cached_file: &Path) -> Option<PathBuf> {
    cached_file
        .ancestors()
        .find(|dir| {
            dir.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("models--"))
        })
        .map(Path::to_path_buf)
}

/// The blob a snapshot pointer owns, if it may be deleted along with it:
/// `None` for plain files (on Windows hf-hub's symlink fallback renames the
/// blob into the snapshot), dangling pointers (copies at other pins can share
/// a blob that's already gone), targets outside the repo's `blobs/`, and blobs
/// another filename still references.
fn unshared_blob(pointer: &Path, deleting: &HashSet<PathBuf>) -> std::io::Result<Option<PathBuf>> {
    let is_symlink = fs::symlink_metadata(pointer)
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false);
    let Some(repo_dir) = hf_repo_dir(pointer).filter(|_| is_symlink) else {
        return Ok(None);
    };
    let blob = match fs::canonicalize(pointer) {
        Ok(blob) => blob,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    // Only delete actual HF blobs, not arbitrary symlink targets.
    let blobs = fs::canonicalize(repo_dir.join("blobs"))?;
    if blob.parent() != Some(blobs.as_path())
        || blob_is_shared(&repo_dir.join("snapshots"), &blob, deleting)?
    {
        return Ok(None);
    }
    Ok(Some(blob))
}

/// Preserve blobs referenced by another filename, including files in subfolders.
/// Listing errors are returned rather than guessing that a blob is unshared.
fn blob_is_shared(dir: &Path, blob: &Path, deleting: &HashSet<PathBuf>) -> std::io::Result<bool> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if deleting.contains(&path) {
            continue;
        }
        let kind = entry.file_type()?;
        if kind.is_dir() {
            if blob_is_shared(&path, blob, deleting)? {
                return Ok(true);
            }
        } else if kind.is_symlink() {
            match fs::canonicalize(&path) {
                Ok(target) if target == blob => return Ok(true),
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }
    }
    Ok(false)
}

/// `fs::remove_file`, where a file that's already gone counts as nothing
/// removed rather than an error, so deleting stays idempotent.
fn remove_file_if_present(path: &Path) -> std::io::Result<bool> {
    match fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        // Name the file: a delete can stop partway through several copies.
        Err(e) => Err(std::io::Error::new(
            e.kind(),
            format!("couldn't remove {}: {}", path.display(), e),
        )),
    }
}

/// Process-local verification marker. Never trust a marker stored beside a model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VerifiedFileStamp {
    size: u64,
    modified: std::time::SystemTime,
    #[cfg(unix)]
    identity: (u64, u64, i64, i64),
}

impl VerifiedFileStamp {
    pub(crate) fn read(path: &Path) -> Result<Self> {
        Self::from_metadata(&fs::metadata(path)?)
    }

    fn from_metadata(metadata: &fs::Metadata) -> Result<Self> {
        anyhow::ensure!(metadata.is_file(), "Model must be a regular file");
        Ok(Self {
            size: metadata.len(),
            modified: metadata.modified()?,
            #[cfg(unix)]
            identity: {
                use std::os::unix::fs::MetadataExt;
                (
                    metadata.dev(),
                    metadata.ino(),
                    metadata.ctime(),
                    metadata.ctime_nsec(),
                )
            },
        })
    }
}

type VerifiedFiles = Mutex<HashMap<(PathBuf, String), VerifiedFileStamp>>;

pub(crate) fn verify_catalog_model(
    model_id: &str,
    quant: &str,
    path: &Path,
    cache: Option<&VerifiedFiles>,
) -> Result<(PathBuf, VerifiedFileStamp)> {
    let expected = catalog::mirror_fallbacks(model_id, quant)
        .into_iter()
        .next()
        .ok_or_else(|| anyhow::anyhow!("Model has no pinned digest"))?;
    let path = path.canonicalize()?;
    let before = VerifiedFileStamp::read(&path)?;
    anyhow::ensure!(
        before.size == expected.size_bytes,
        "Model size does not match the pinned catalog; delete and download it again"
    );
    if let Some(cache) = cache {
        let key = (path.clone(), expected.sha256);
        if cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key) != Some(&before) {
            verify_model_digest(&path, &before, &key.1)?;
            cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(key, before.clone());
        }
    } else {
        verify_model_digest(&path, &before, &expected.sha256)?;
    }
    Ok((path, before))
}

fn verify_model_digest(
    path: &Path,
    stamp: &VerifiedFileStamp,
    expected_sha256: &str,
) -> Result<()> {
    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let mut file = options.open(path)?;
    anyhow::ensure!(
        stamp == &VerifiedFileStamp::from_metadata(&file.metadata()?)?,
        "Model changed before integrity verification"
    );
    anyhow::ensure!(
        download::compute_sha256(&mut file)? == expected_sha256,
        "Model SHA256 does not match the pinned catalog; delete and download it again"
    );
    anyhow::ensure!(
        stamp == &VerifiedFileStamp::from_metadata(&file.metadata()?)?
            && stamp == &VerifiedFileStamp::read(path)?,
        "Model changed during integrity verification"
    );
    Ok(())
}

pub struct ModelManager {
    app_handle: AppHandle,
    models_dir: PathBuf,
    verified_files: VerifiedFiles,
    active_download: Mutex<Option<(String, CancellationToken)>>,
}

pub(crate) fn model_file_path_in(model: &ModelInfo, models_dir: &Path) -> Option<PathBuf> {
    file_path_in(&model.source, &model.filename, models_dir)
}

fn file_path_in(source: &ModelSource, filename: &str, models_dir: &Path) -> Option<PathBuf> {
    let ModelSource::HuggingFace { repo_id, revision } = source else {
        return None;
    };
    hf_cached_path(repo_id, revision, filename).or_else(|| {
        let path = models_dir.join(filename);
        path.is_file().then_some(path)
    })
}

impl ModelManager {
    pub fn new(app_handle: &AppHandle) -> Result<Self> {
        let models_dir = crate::portable::app_data_dir(app_handle)
            .map_err(|e| anyhow::anyhow!("Failed to get app data dir: {}", e))?
            .join("models");
        fs::create_dir_all(&models_dir)?;
        Ok(Self {
            app_handle: app_handle.clone(),
            models_dir,
            verified_files: Mutex::new(HashMap::new()),
            active_download: Mutex::new(None),
        })
    }

    /// Startup is nonblocking; the same single-flight downloader serves UI requests.
    pub fn start_default_download(self: &Arc<Self>) {
        let id = catalog::default_model_id();
        if self
            .get_model_info(id)
            .is_some_and(|model| !model.is_downloaded)
        {
            let manager = Arc::clone(self);
            tauri::async_runtime::spawn(async move {
                let _ = manager.download_model(id, None).await;
            });
        }
    }

    pub fn get_available_models(&self) -> Vec<ModelInfo> {
        catalog::CATALOG
            .iter()
            .map(|descriptor| self.model_info(descriptor))
            .collect()
    }

    pub fn get_model_info(&self, model_id: &str) -> Option<ModelInfo> {
        catalog::model_descriptor(model_id).map(|descriptor| self.model_info(descriptor))
    }

    fn model_info(&self, descriptor: &ModelDescriptor) -> ModelInfo {
        let settings = get_settings(&self.app_handle);
        let quant = (settings.selected_model == descriptor.id)
            .then_some(settings.selected_model_quant.as_deref())
            .flatten();
        let active = self.active_download.lock().unwrap();
        let mut info = descriptor.model_info_on_disk(&self.models_dir, quant);
        info.downloading_quant = active.as_ref().map(|(quant, _)| quant.clone());
        info.is_downloading = info.downloading_quant.is_some();
        info
    }

    pub async fn download_model(
        self: &Arc<Self>,
        model_id: &str,
        quant: Option<&str>,
    ) -> Result<()> {
        let model = catalog::model_descriptor(model_id)
            .ok_or_else(|| anyhow::anyhow!("Model not found: {model_id}"))?;
        let settings = get_settings(&self.app_handle);
        let file = match quant {
            Some(quant) => model.files.iter().find(|file| file.quant == quant),
            None => model.selected_file(settings.selected_model_quant.as_deref()),
        }
        .ok_or_else(|| anyhow::anyhow!("選択した量子化はカタログにありません。"))?;

        let cancel = CancellationToken::new();
        {
            let mut active = self.active_download.lock().unwrap();
            anyhow::ensure!(active.is_none(), "別の量子化を取得中です。");
            *active = Some((file.quant.clone(), cancel.clone()));
        }
        let _ = ModelsUpdated.emit(&self.app_handle);
        let result = self.download_quant_file(model, file, &cancel).await;
        *self.active_download.lock().unwrap() = None;

        if cancel.is_cancelled() || matches!(result, Ok(false)) {
            let _ = ModelDownloadCancelled(model_id.to_string()).emit(&self.app_handle);
            return Ok(());
        }
        if let Err(error) = result {
            error!("Model download failed for {model_id}: {error:#}");
            let _ = ModelDownloadFailed {
                model_id: model_id.to_string(),
                error: error.to_string(),
            }
            .emit(&self.app_handle);
            return Err(error);
        }
        let _ = ModelDownloadComplete(model_id.to_string()).emit(&self.app_handle);
        Ok(())
    }

    async fn download_quant_file(
        self: &Arc<Self>,
        model: &'static ModelDescriptor,
        file: &'static QuantFile,
        cancel: &CancellationToken,
    ) -> Result<bool> {
        if let Some(path) = file_path_in(&model.source, &file.filename, &self.models_dir) {
            let manager = Arc::clone(self);
            let _ = ModelVerificationStarted(model.id.clone()).emit(&self.app_handle);
            let result = tokio::task::spawn_blocking(move || {
                manager.verify_existing_model(&model.id, &file.quant, &path)
            })
            .await?;
            let _ = ModelVerificationCompleted(model.id.clone()).emit(&self.app_handle);
            result?;
            return Ok(true);
        }
        let mirror = catalog::mirror_fallbacks(&model.id, &file.quant)
            .into_iter()
            .next()
            .ok_or_else(|| anyhow::anyhow!("Model not in catalog"))?;
        self.download_from_mirror(&model.id, file, &mirror, cancel)
            .await
    }

    /// Download into the models directory, keeping partial bytes on cancellation.
    async fn download_from_mirror(
        &self,
        model_id: &str,
        file: &QuantFile,
        mirror: &crate::catalog::MirrorFile,
        cancel_token: &CancellationToken,
    ) -> Result<bool> {
        fs::create_dir_all(&self.models_dir)?;
        let filename = &file.filename;
        let model_path = self.models_dir.join(filename);
        let partial_path = PartialPath::new(&self.models_dir.join(format!("{filename}.partial")))?;

        if model_path.exists() {
            self.verify_existing_model(model_id, &file.quant, &model_path)?;
            return Ok(true);
        }

        match self
            .download_http_resumable(
                model_id,
                &mirror.url,
                &partial_path,
                Some(mirror.size_bytes),
                Some(&mirror.sha256),
                cancel_token,
            )
            .await?
        {
            HttpDownloadOutcome::Cancelled => Ok(false),
            HttpDownloadOutcome::Completed => {
                partial_path.rename_to(filename)?;
                info!(
                    "Mirror download of {} completed and verified ({:?})",
                    filename, model_path
                );
                Ok(true)
            }
        }
    }

    fn delete_hf_cache_file(
        repo_id: &str,
        revision: &str,
        filename: &str,
    ) -> std::io::Result<bool> {
        Self::delete_hf_cache_file_in(&hf_caches(), repo_id, revision, filename)
    }

    /// Remove every cached copy of this filename and its unshared blobs.
    /// Leave the repo's other files and empty directories alone.
    fn delete_hf_cache_file_in(
        caches: &[PathBuf],
        repo_id: &str,
        revision: &str,
        filename: &str,
    ) -> std::io::Result<bool> {
        let pointers = hf_cached_paths_in(caches, repo_id, revision, filename);
        let deleting: HashSet<PathBuf> = pointers.iter().cloned().collect();

        let mut deleted = false;
        for pointer in pointers {
            // The blob goes first: if it can't be removed, the pointer still
            // marks the model as downloaded, which stays true.
            match unshared_blob(&pointer, &deleting) {
                Ok(Some(blob)) => {
                    info!("Deleting HF cache blob at: {:?}", blob);
                    deleted |= remove_file_if_present(&blob)?;
                }
                Ok(None) => {}
                // Can't tell which blob it is or whether it's shared (e.g.
                // canonicalize is unsupported on some Windows volumes): keep
                // the blob rather than fail the delete or guess. At worst
                // its space stays used.
                Err(e) => warn!("Keeping HF cache blob for {:?}: {}", pointer, e),
            }
            info!("Deleting HF cache file at: {:?}", pointer);
            deleted |= remove_file_if_present(&pointer)?;
        }

        Ok(deleted)
    }

    pub fn delete_model(
        &self,
        model_id: &str,
        selected_only: bool,
        unload: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        let model = catalog::model_descriptor(model_id)
            .ok_or_else(|| anyhow::anyhow!("Model not found: {model_id}"))?;
        anyhow::ensure!(
            self.active_download.lock().unwrap().is_none(),
            "Model is currently downloading: {model_id}"
        );
        // Unloading emits a tray update, which reads the download slot.
        unload()?;
        let selected = if selected_only {
            model.selected_file(
                get_settings(&self.app_handle)
                    .selected_model_quant
                    .as_deref(),
            )
        } else {
            None
        };
        let active = self.active_download.lock().unwrap();
        anyhow::ensure!(
            active.is_none(),
            "Model is currently downloading: {model_id}"
        );
        for file in model
            .files
            .iter()
            .filter(|file| selected.is_none_or(|selected| file.quant == selected.quant))
        {
            if let ModelSource::HuggingFace { repo_id, revision } = &model.source {
                Self::delete_hf_cache_file(repo_id, revision, &file.filename)?;
            }
            remove_file_if_present(&self.models_dir.join(&file.filename))?;
            remove_file_if_present(&self.models_dir.join(format!("{}.partial", file.filename)))?;
        }
        drop(active);
        let _ = ModelDeleted(model_id.to_string()).emit(&self.app_handle);
        Ok(())
    }

    /// Admit existing/cache files only after checking the immutable catalog digest.
    fn verify_existing_model(
        &self,
        model_id: &str,
        quant: &str,
        path: &Path,
    ) -> Result<(PathBuf, VerifiedFileStamp)> {
        verify_catalog_model(model_id, quant, path, Some(&self.verified_files))
    }

    pub fn get_model_path(&self, model_id: &str) -> Result<PathBuf> {
        self.get_verified_model(model_id).map(|(path, _)| path)
    }

    /// The selected quant's verified path, with the stamp the engine checks
    /// again before every worker load.
    pub(crate) fn get_verified_model(
        &self,
        model_id: &str,
    ) -> Result<(PathBuf, VerifiedFileStamp)> {
        let settings = get_settings(&self.app_handle);
        let quant = if settings.selected_model == model_id {
            settings.selected_model_quant.as_deref()
        } else {
            None
        };
        self.get_verified_model_for_quant(model_id, quant)
    }

    pub(crate) fn get_model_path_for_quant(
        &self,
        model_id: &str,
        quant: Option<&str>,
    ) -> Result<PathBuf> {
        self.get_verified_model_for_quant(model_id, quant)
            .map(|(path, _)| path)
    }

    pub(crate) fn get_verified_model_for_quant(
        &self,
        model_id: &str,
        quant: Option<&str>,
    ) -> Result<(PathBuf, VerifiedFileStamp)> {
        let model = catalog::model_descriptor(model_id)
            .ok_or_else(|| anyhow::anyhow!("Model not found: {model_id}"))?;
        let file = model
            .selected_file(quant)
            .ok_or_else(|| anyhow::anyhow!("Model has no catalog files: {model_id}"))?;
        let Some(path) = file_path_in(&model.source, &file.filename, &self.models_dir) else {
            let _ = ModelsUpdated.emit(&self.app_handle);
            anyhow::bail!("Complete model file not found: {model_id}");
        };
        let (path, stamp) = self.verify_existing_model(model_id, &file.quant, &path)?;
        anyhow::ensure!(
            GgufHeaderProber.probe_file(&path).verdict == Compatibility::Compatible,
            "Model file is not a supported fastconformer GGUF: {}",
            path.display()
        );
        Ok((path, stamp))
    }

    pub fn cancel_download(&self, model_id: &str) -> Result<()> {
        anyhow::ensure!(
            catalog::model_descriptor(model_id).is_some(),
            "Model not found: {model_id}"
        );
        if let Some((_, cancel)) = self.active_download.lock().unwrap().as_ref() {
            cancel.cancel();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn registry_descriptor_is_haas_only() {
        let models: Vec<_> = crate::catalog::CATALOG
            .iter()
            .map(|desc| desc.to_model_info(&DiskStatus::default(), None))
            .collect();
        assert_eq!(models.len(), 1);
        let model = &models[0];
        assert_eq!(model.id, "haas-ja-v1.5");
        assert_eq!(model.name, "Haas-ja-v1.5");
        assert_eq!(model.filename, "Haas-616M-ja-v1.5-Q8_0.gguf");
        assert_eq!(model.supported_languages, vec!["ja"]);
        assert!(!model.supports_language_selection);
        assert!(!model.supports_translation);
        assert!(model.supports_streaming);
        assert!(!model.supports_language_detection);
        assert!(!model.is_custom);
        assert!(!model.is_downloaded);
        assert!(model.is_recommended);
    }

    #[test]
    fn disk_inventory_keeps_other_quantizations_visible() {
        let dir = TempDir::new().unwrap();
        let model = &catalog::CATALOG[0];
        let mut local = model.clone();
        local.source = ModelSource::HuggingFace {
            repo_id: "test/uncached-model".into(),
            revision: "test-pin".into(),
        };
        let q4 = local.selected_file(Some("Q4_K")).unwrap();
        let q5 = local.selected_file(Some("Q5_K")).unwrap();
        fs::write(dir.path().join(&q4.filename), b"complete").unwrap();
        fs::write(
            dir.path().join(format!("{}.partial", q5.filename)),
            b"partial",
        )
        .unwrap();

        let info = local.model_info_on_disk(dir.path(), Some("Q5_K"));
        assert_eq!(info.filename, q5.filename);
        assert_eq!(info.partial_size, 7);
        assert!(!info.is_downloaded);
        assert!(info.path.is_none());
        assert!(info
            .quants
            .iter()
            .any(|file| file.quant == "Q4_K" && file.is_downloaded));
        let info = local.model_info_on_disk(dir.path(), Some("Q4_K"));
        assert!(info.is_downloaded);
        assert_eq!(info.partial_size, 0);
        assert!(info.path.unwrap().ends_with(&q4.filename));
    }

    #[test]
    fn model_integrity_rejects_wrong_size_and_wrong_digest() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("model.gguf");
        fs::write(&path, b"wrong").unwrap();
        let model = &catalog::CATALOG[0];
        let quant = &model.default_file().unwrap().quant;
        let error = verify_catalog_model(&model.id, quant, &path, None).unwrap_err();
        assert!(error.to_string().contains("Model size"));
        let stamp = VerifiedFileStamp::read(&path).unwrap();
        let error = verify_model_digest(&path, &stamp, &"0".repeat(64)).unwrap_err();
        assert!(error.to_string().contains("Model SHA256"));
    }

    #[test]
    fn cache_reuses_only_the_pinned_file() {
        let dir = TempDir::new().unwrap();
        let cache = dir.path().to_path_buf();
        let snapshots = dir
            .path()
            .join("models--Holy-fox--haas-ja-v1.5-GGUF/snapshots");
        let model = &crate::catalog::CATALOG[0];
        let filename = &model.default_file().unwrap().filename;
        let ModelSource::HuggingFace { repo_id, revision } = &model.source else {
            panic!();
        };
        fs::create_dir_all(snapshots.join("other-revision")).unwrap();
        fs::write(snapshots.join("other-revision").join(filename), b"old").unwrap();
        assert!(hf_cached_path_in(&[cache.clone()], repo_id, revision, filename).is_none());
        let pin = snapshots.join(revision);
        fs::create_dir_all(&pin).unwrap();
        fs::write(pin.join(filename), b"pinned").unwrap();
        assert_eq!(
            hf_cached_path_in(&[cache], repo_id, revision, filename),
            Some(pin.join(filename))
        );
    }
}
