//! GGUF capability probing for the bundled recognition model.
//! Haas exports a fastconformer header; its Japanese-only ASR
//! capabilities are fixed even when optional STT metadata keys are absent.

use serde::{Deserialize, Serialize};
use specta::Type;
use std::path::Path;

use super::gguf_meta::{self, GgufError, GgufMetadata};

pub const KNOWN_ARCHES: &[&str] = &["fastconformer"];

const KEY_ARCH: &str = "general.architecture";
const KEY_NAME: &str = "general.name";
const PROBE_KEYS: &[&str] = &[KEY_ARCH, KEY_NAME];

/// How confident we are that Handy can run a given model, judged from its GGUF
/// header alone (pre-download).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum Compatibility {
    /// Parsed as GGUF with the supported speech.cpp architecture.
    Compatible,
    /// Parsed as GGUF, but the architecture is unknown to us — might work.
    MaybeIncompatible,
    /// Not a GGUF we can use (bad magic, unsupported version, malformed).
    Unsupported,
    /// We haven't looked yet.
    #[default]
    Unknown,
}

/// Capabilities read from a supported GGUF; unknown files retain unset fields.
#[derive(Debug, Clone, Default, Serialize, Deserialize, Type)]
pub struct CapabilityProbe {
    pub verdict: Compatibility,
    /// `general.name`, when present.
    pub display_name: Option<String>,
    /// `general.architecture`, when present.
    pub architecture: Option<String>,
    /// `stt.variant`, when present.
    pub variant: Option<String>,
    /// `general.languages` — transcribable language codes.
    pub languages: Option<Vec<String>>,
    /// `stt.capability.streaming` — native live-streaming support.
    pub supports_streaming: Option<bool>,
    /// `stt.capability.translate` — translation to English.
    pub supports_translation: Option<bool>,
    /// `stt.capability.lang_detect` — automatic language detection.
    pub supports_language_detect: Option<bool>,
    pub supports_timestamps: Option<bool>,
    pub supports_long_form: Option<bool>,
}

impl CapabilityProbe {
    /// A probe for something we definitively could not read as a usable GGUF.
    pub fn unsupported() -> Self {
        CapabilityProbe {
            verdict: Compatibility::Unsupported,
            ..Default::default()
        }
    }

    /// Haas capabilities do not depend on speech.cpp-specific STT keys.
    pub fn from_metadata(meta: &GgufMetadata) -> Self {
        let architecture = meta.get_str(KEY_ARCH).map(str::to_string);
        let haas = architecture
            .as_deref()
            .is_some_and(|arch| KNOWN_ARCHES.contains(&arch));
        CapabilityProbe {
            verdict: if haas {
                Compatibility::Compatible
            } else {
                Compatibility::MaybeIncompatible
            },
            display_name: meta.get_str(KEY_NAME).map(str::to_string),
            architecture,
            variant: None,
            languages: haas.then(|| vec!["ja".to_string()]),
            supports_streaming: haas.then(|| meta.get_str(KEY_NAME) == Some("Haas-ja-v1.5")),
            supports_translation: haas.then_some(false),
            supports_language_detect: haas.then_some(false),
            supports_timestamps: haas.then_some(false),
            supports_long_form: haas.then_some(false),
        }
    }
}

/// Reads model capabilities from a local GGUF header without loading tensors.
pub trait CapabilityProber: Send + Sync {
    /// Probe a GGUF already on disk.
    fn probe_file(&self, path: &Path) -> CapabilityProbe;
}

/// Pure-Rust prober backed by [`crate::managers::gguf_meta`]. The default and,
/// for the foreseeable future, only implementation.
pub struct GgufHeaderProber;

impl CapabilityProber for GgufHeaderProber {
    fn probe_file(&self, path: &Path) -> CapabilityProbe {
        match read_header_metadata(path) {
            Ok(meta) => CapabilityProbe::from_metadata(&meta),
            Err(_) => CapabilityProbe::unsupported(),
        }
    }
}

/// Read just enough of `path` to parse its GGUF metadata header, without ever
/// loading the (potentially multi-GB) tensor data. Grows the prefix
/// geometrically if a header is unusually large.
fn read_header_metadata(path: &Path) -> Result<GgufMetadata, GgufError> {
    // The KV metadata block precedes the tensor-info table. Shipping ASR models
    // place all of it well within the first 64 KiB, so that's the common-case
    // read. Older / community GGUFs may carry it deeper, so the loop grows the
    // prefix geometrically (jumping straight to the size the parser reports it
    // needs) up to a hard cap.
    const INITIAL_PREFIX: usize = 64 << 10; // 64 KiB
    const MAX_PREFIX: usize = 16 << 20; // 16 MiB

    /// Read up to `size` bytes from the start of `path`, tolerating short reads.
    fn read_prefix(path: &Path, size: usize) -> std::io::Result<Vec<u8>> {
        use std::io::Read;
        let mut file = std::fs::File::open(path)?;
        let mut buf = vec![0u8; size];
        let mut filled = 0;
        while filled < buf.len() {
            match file.read(&mut buf[filled..]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        buf.truncate(filled);
        Ok(buf)
    }

    let mut size = INITIAL_PREFIX;
    loop {
        let buf = read_prefix(path, size).map_err(|_| GgufError::Malformed("cannot read file"))?;
        let read_len = buf.len();
        match gguf_meta::parse_header(&buf, PROBE_KEYS) {
            Ok(meta) => return Ok(meta),
            Err(GgufError::Truncated { needed }) => {
                if read_len < size {
                    // Hit EOF and still truncated → file shorter than its header.
                    return Err(GgufError::Malformed("file shorter than its header"));
                }
                let next = needed.max(size.saturating_mul(2)).min(MAX_PREFIX);
                if next <= size {
                    return Err(GgufError::Truncated { needed });
                }
                size = next;
            }
            Err(e) => return Err(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_string(out: &mut Vec<u8>, value: &str) {
        out.extend_from_slice(&(value.len() as u64).to_le_bytes());
        out.extend_from_slice(value.as_bytes());
    }

    fn gguf_header(architecture: &str, name: &str) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        for (key, value) in [(KEY_ARCH, architecture), (KEY_NAME, name)] {
            push_string(&mut bytes, key);
            bytes.extend_from_slice(&8u32.to_le_bytes()); // GGUF string
            push_string(&mut bytes, value);
        }
        bytes
    }

    #[test]
    fn model_probe_reads_haas_header_without_optional_stt_keys() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("haas.gguf");
        std::fs::write(&path, gguf_header("fastconformer", "Haas-ja-v1.5")).unwrap();
        let probe = GgufHeaderProber.probe_file(&path);
        assert_eq!(KNOWN_ARCHES, &["fastconformer"]);
        assert_eq!(probe.verdict, Compatibility::Compatible);
        assert_eq!(probe.display_name.as_deref(), Some("Haas-ja-v1.5"));
        assert_eq!(probe.architecture.as_deref(), Some("fastconformer"));
        assert_eq!(probe.languages, Some(vec!["ja".into()]));
        assert_eq!(probe.supports_streaming, Some(true));
        assert_eq!(probe.supports_translation, Some(false));
        assert_eq!(probe.supports_language_detect, Some(false));
        assert_eq!(probe.supports_timestamps, Some(false));
        assert_eq!(probe.supports_long_form, Some(false));
    }

    #[test]
    fn model_probe_allows_a_different_fastconformer_name() {
        let meta = gguf_meta::parse_header(
            &gguf_header("fastconformer", "FastConformer fixture"),
            PROBE_KEYS,
        )
        .unwrap();
        assert_eq!(
            CapabilityProbe::from_metadata(&meta).verdict,
            Compatibility::Compatible
        );
    }

    #[test]
    fn model_probe_does_not_claim_other_architectures() {
        for arch in ["whisper", "parakeet", "llama"] {
            let meta =
                gguf_meta::parse_header(&gguf_header(arch, "Haas-ja-v1.5"), PROBE_KEYS).unwrap();
            let probe = CapabilityProbe::from_metadata(&meta);
            assert_ne!(probe.verdict, Compatibility::Compatible);
            assert_eq!(probe.languages, None);
        }
    }

    #[test]
    fn model_probe_rejects_invalid_file() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("invalid.gguf");
        std::fs::write(&path, b"not a model file").unwrap();
        assert_eq!(
            GgufHeaderProber.probe_file(&path).verdict,
            Compatibility::Unsupported
        );
    }
}
