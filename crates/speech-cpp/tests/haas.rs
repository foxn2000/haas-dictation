use speech_cpp::{devices, Model, TranscribeOptions};
use std::path::PathBuf;
use std::sync::Mutex;

// In particular, serialize the environment read with ggml's first device initialization.
static TEST_LOCK: Mutex<()> = Mutex::new(());

fn model() -> Option<Model> {
    let Some(path) = std::env::var_os("HAAS_MODEL_PATH") else {
        println!("Skipping Haas model test: HAAS_MODEL_PATH is unset");
        return None;
    };
    let model = Model::load(&PathBuf::from(path), "gpu").expect("load Haas on Metal");
    println!(
        "speech.cpp {}: {} on {}",
        speech_cpp::version(),
        model.name(),
        model.device()
    );
    assert!(model.device().starts_with("MTL"), "expected Metal device");
    Some(model)
}

fn audio() -> (Vec<f32>, u32) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../testdata/a16k.wav");
    let mut reader = hound::WavReader::open(path).expect("open test audio");
    let spec = reader.spec();
    assert_eq!(spec.channels, 1);
    assert_eq!(spec.sample_rate, 16_000);
    assert_eq!(spec.bits_per_sample, 16);
    assert_eq!(spec.sample_format, hound::SampleFormat::Int);
    let samples = reader
        .samples::<i16>()
        .map(|s| f32::from(s.expect("PCM sample")) / 32768.0)
        .collect();
    (samples, spec.sample_rate)
}

#[test]
fn plain_transcription() {
    let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(model) = model() else {
        return;
    };
    let (samples, rate) = audio();
    let text = model
        .transcribe(&samples, rate, &TranscribeOptions::default())
        .expect("plain transcription");
    println!("Plain: {text}");
    assert!(text.contains("アンソロピック"), "{text}");
}

#[test]
fn keyword_transcription() {
    let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(model) = model() else {
        return;
    };
    let (samples, rate) = audio();
    let opts = TranscribeOptions {
        keywords: Some("Anthropic=アンソロピック\nClaude=クロード".into()),
        keywords_alpha: Some(2.0),
        keywords_guard: Some(true),
    };
    let text = model
        .transcribe(&samples, rate, &opts)
        .expect("keyword transcription");
    println!("Keywords: {text}");
    assert!(text.contains("Anthropic"), "{text}");
    assert!(text.contains("Claude"), "{text}");
}

#[test]
fn invalid_option() {
    let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(model) = model() else {
        return;
    };
    let (samples, rate) = audio();
    let opts = TranscribeOptions {
        keywords_alpha: Some(-1.0),
        ..Default::default()
    };
    let error = model
        .transcribe(&samples, rate, &opts)
        .expect_err("negative alpha must fail");
    println!("Invalid option: {error}");
    assert!(!error.message.is_empty());
    assert_eq!(error.status, -3);
    assert_eq!(error.option.as_deref(), Some("keywords_alpha"));
}

#[test]
fn device_enumeration() {
    let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let devices = devices();
    println!("Devices: {devices:?}");
    assert!(!devices.is_empty());
}
