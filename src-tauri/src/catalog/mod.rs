//! The bundled recognition catalog, with immutable HF revisions and file hashes.

use std::collections::HashMap;

use once_cell::sync::Lazy;
use serde::Deserialize;

use crate::managers::model::{ModelDescriptor, ModelSource, QuantFile};
use crate::managers::model_capabilities::{CapabilityProbe, Compatibility};

const SCHEMA: u32 = 2;

#[derive(Deserialize)]
struct CatalogRoot {
    schema: u32,
    models: Vec<CatalogModel>,
}

#[derive(Deserialize)]
struct CatalogModel {
    id: String,
    name: String,
    description: String,
    repository: String,
    revision: String,
    family: String,
    languages: Vec<String>,
    capabilities: CatalogCaps,
    quant: String,
    role: String,
    curated: bool,
    files: HashMap<String, CatalogFile>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CatalogCaps {
    streaming: bool,
    translate: bool,
    language_detection: bool,
    timestamps: bool,
    long_form: bool,
}

#[derive(Deserialize)]
struct CatalogFile {
    filename: String,
    size: u64,
    sha256: String,
}

static ROOT: Lazy<CatalogRoot> = Lazy::new(|| {
    let root: CatalogRoot = serde_json::from_str(include_str!("catalog.json"))
        .expect("bundled catalog.json matches the catalog schema");
    assert_eq!(root.schema, SCHEMA, "unsupported bundled catalog schema");
    assert_eq!(root.models.len(), 1, "only Haas is supported");
    let model = &root.models[0];
    assert_eq!(model.role, "asr");
    assert!(model.files.contains_key(&model.quant));
    assert!(!model.capabilities.timestamps && !model.capabilities.long_form);
    root
});

pub static CATALOG: Lazy<Vec<ModelDescriptor>> = Lazy::new(|| {
    ROOT.models
        .iter()
        .map(|m| {
            let mut files: Vec<QuantFile> = m
                .files
                .iter()
                .map(|(quant, file)| QuantFile {
                    filename: file.filename.clone(),
                    quant: quant.clone(),
                    size_bytes: file.size,
                })
                .collect();
            files.sort_by_key(|f| std::cmp::Reverse(f.size_bytes));
            ModelDescriptor {
                id: m.id.clone(),
                source: ModelSource::HuggingFace {
                    repo_id: m.repository.clone(),
                    revision: m.revision.clone(),
                },
                name: m.name.clone(),
                description: m.description.clone(),
                caps: CapabilityProbe {
                    verdict: Compatibility::Compatible,
                    architecture: Some(m.family.clone()),
                    languages: Some(m.languages.clone()),
                    supports_streaming: Some(m.capabilities.streaming),
                    supports_translation: Some(m.capabilities.translate),
                    supports_language_detect: Some(m.capabilities.language_detection),
                    supports_timestamps: Some(m.capabilities.timestamps),
                    supports_long_form: Some(m.capabilities.long_form),
                    ..Default::default()
                },
                files,
                default_quant: Some(m.quant.clone()),
                // No measured benchmark scores are published for this fork.
                speed_score: 0.0,
                accuracy_score: 0.0,
                recommended: m.curated,
            }
        })
        .collect()
});
pub fn default_model_id() -> &'static str {
    &CATALOG[0].id
}

pub(crate) fn model_descriptor(model_id: &str) -> Option<&'static ModelDescriptor> {
    CATALOG.iter().find(|model| model.id == model_id)
}

pub(crate) fn resolve_selection(
    model_id: &str,
    quant: Option<&str>,
) -> (&'static str, Option<&'static str>) {
    let model = model_descriptor(model_id).unwrap_or(&CATALOG[0]);
    let quant = model
        .files
        .iter()
        .find(|file| Some(file.quant.as_str()) == quant)
        .map(|file| file.quant.as_str());
    (&model.id, quant)
}

/// Direct HTTP fallback for hf-hub, with the same pin and trust anchor.
/// Haas is hosted on HF; the upstream Handy mirror does not host it.
pub struct MirrorFile {
    pub url: String,
    pub sha256: String,
    pub size_bytes: u64,
}

pub fn mirror_fallbacks(model_id: &str, quant: &str) -> Vec<MirrorFile> {
    ROOT.models
        .iter()
        .filter(|m| m.id == model_id)
        .filter_map(|m| {
            let file = m.files.get(quant)?;
            Some(MirrorFile {
                url: format!(
                    "https://huggingface.co/{}/resolve/{}/{}",
                    m.repository, m.revision, file.filename
                ),
                sha256: file.sha256.clone(),
                size_bytes: file.size,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_offers_only_haas() {
        assert_eq!(CATALOG.len(), 1);
        let model = &CATALOG[0];
        assert_eq!(model.id, "haas-ja-v1.0");
        assert_eq!(model.name, "Haas-ja-v1.0");
        assert_eq!(model.caps.architecture.as_deref(), Some("fastconformer"));
        assert_eq!(model.caps.languages, Some(vec!["ja".into()]));
        assert_eq!(model.caps.supports_streaming, Some(false));
        assert_eq!(model.caps.supports_translation, Some(false));
        assert_eq!(model.caps.supports_language_detect, Some(false));
        assert_eq!(model.caps.supports_timestamps, Some(false));
        assert_eq!(model.caps.supports_long_form, Some(false));
        assert!(model.recommended);
        let ModelSource::HuggingFace { repo_id, revision } = &model.source else {
            panic!("Haas must be pinned to HF");
        };
        assert_eq!(repo_id, "sakasegawa/Haas-ja-v1.0-GGUF");
        assert_eq!(revision, "6b965d5007ba780585de51549d57a8c1c0d67c7e");
    }

    #[test]
    fn catalog_contains_verified_quant_files() {
        let model = &ROOT.models[0];
        assert_eq!(model.quant, "Q8_0");
        let expected = [
            (
                "Q8_0",
                656381472,
                "cd5f60b2f1c411404b83fca4a65e3ce30a26d9e951b6a346529e65f22758afeb",
            ),
            (
                "F16",
                1233128832,
                "f752e02f68c1dfff795900e40aa82e5302976fb5360080fcbd330d8b3c992cd8",
            ),
            (
                "Q6_K",
                508898848,
                "19b33195b691abda293648a02702086754e1392728871d0dafcd3d50682f5dc3",
            ),
            (
                "Q5_K",
                428021280,
                "880ee2d3068b98834d88cff5794442a7f36f1808a6b365a5f6188a060b689658",
            ),
            (
                "Q4_K",
                351901216,
                "d24d53f29b75214a933ff482b0de1217e0a800f4118cca39ad6cf03609a89d6f",
            ),
        ];
        assert_eq!(model.files.len(), expected.len());
        for (quant, size, hash) in expected {
            let file = &model.files[quant];
            assert_eq!(file.filename, format!("Haas-616M-ja-v1.0-{quant}.gguf"));
            assert_eq!(file.size, size);
            assert_eq!(file.sha256, hash);
        }
        let id = default_model_id();
        for (quant, file) in &model.files {
            let fallback = mirror_fallbacks(id, quant).pop().unwrap();
            assert!(fallback.url.contains(&model.revision));
            assert!(fallback.url.ends_with(&file.filename));
            assert_eq!(fallback.sha256, file.sha256);
            assert_eq!(fallback.size_bytes, file.size);
        }
        assert!(mirror_fallbacks("small", "Q8_0").is_empty());
        assert!(mirror_fallbacks(id, "Q2_K").is_empty());
    }

    #[test]
    fn saved_selection_resolves_against_current_catalog() {
        let id = default_model_id();
        assert_eq!(resolve_selection("retired", None), (id, None));
        assert_eq!(
            resolve_selection("retired", Some("Q5_K")),
            (id, Some("Q5_K"))
        );
        assert_eq!(resolve_selection(id, Some("Q2_K")), (id, None));
        let model = model_descriptor(id).unwrap();
        assert_eq!(model.selected_file(Some("Q5_K")).unwrap().quant, "Q5_K");
        assert_eq!(model.selected_file(Some("Q2_K")).unwrap().quant, "Q8_0");
    }
}
