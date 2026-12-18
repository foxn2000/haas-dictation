//! The small speaker network is needed only when enrolling, never for dictation.
use super::{hf_cached_path, HttpDownloadOutcome, ModelManager, PartialPath};
use sha2::{Digest, Sha256};
use std::{fs::OpenOptions, io::Read, path::Path};
use tokio_util::sync::CancellationToken;

const REPO: &str = "third-intelligence/Haas-ja-v1.5-ONNX";
const REVISION: &str = "c456bae7792f550169e40c6141ce311f112795c7";
const REMOTE: &str = "Haas-ja-v1.5-int8/speaker.onnx";
const LOCAL: &str = "speaker.onnx";
const SIZE: u64 = 51_206_672;
const DIGEST: &str = "f7d34d354a5e6d00b55be8d5eba4fc1cc923a518ab068669d45264cdec10e74a";

// Verify the exact buffer passed to ONNX Runtime, including for pre-existing files.
fn read_verified(path: &Path) -> Option<Vec<u8>> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let file = options.open(path).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.len() != SIZE {
        return None;
    }
    let mut bytes = Vec::with_capacity(SIZE as usize);
    file.take(SIZE + 1).read_to_end(&mut bytes).ok()?;
    (bytes.len() as u64 == SIZE && format!("{:x}", Sha256::digest(&bytes)) == DIGEST)
        .then_some(bytes)
}

impl ModelManager {
    pub(crate) fn speaker_model(&self) -> Option<Vec<u8>> {
        read_verified(&self.models_dir.join(LOCAL)).or_else(|| {
            let cached = hf_cached_path(REPO, REVISION, REMOTE)?
                .canonicalize()
                .ok()?;
            read_verified(&cached)
        })
    }

    pub(crate) async fn prepare_speaker_model(&self) -> Result<(), String> {
        const FAILURE: &str =
            "声紋登録用モデルを取得できませんでした。接続を確認し、もう一度取得してください。";
        // Two enrollment windows must never write to the same partial file.
        static DOWNLOAD: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
        let _guard = DOWNLOAD
            .try_lock()
            .map_err(|_| "声紋登録用モデルを取得中です。")?;
        if self.speaker_model().is_some() {
            return Ok(());
        }
        let partial =
            PartialPath::new(&self.models_dir.join("speaker.onnx.partial")).map_err(|_| FAILURE)?;
        let url = format!("https://huggingface.co/{REPO}/resolve/{REVISION}/{REMOTE}");
        match self
            .download_http_resumable(
                "haas-speaker",
                &url,
                &partial,
                Some(SIZE),
                Some(DIGEST),
                &CancellationToken::new(),
            )
            .await
        {
            Ok(HttpDownloadOutcome::Completed) => {
                partial.rename_to(LOCAL).map_err(|_| FAILURE.into())
            }
            _ => Err(FAILURE.into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_missing_truncated_and_wrong_speaker_models() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(LOCAL);
        assert!(read_verified(&path).is_none());
        let file = std::fs::File::create(&path).unwrap();
        assert!(read_verified(&path).is_none());
        file.set_len(SIZE).unwrap();
        assert!(read_verified(&path).is_none());
    }
}
