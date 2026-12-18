use speech_cpp::{devices, Model, TranscribeOptions, TranscriptMode};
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
    let path = std::env::var_os("HAAS_TEST_WAV")
        .expect("set HAAS_TEST_WAV to a 16 kHz mono PCM16 WAV saying アンソロピック and クロード");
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
    assert!(text.contains("アンソロピック"));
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
        ..Default::default()
    };
    let text = model
        .transcribe(&samples, rate, &opts)
        .expect("keyword transcription");
    assert!(text.contains("Anthropic"));
    assert!(text.contains("Claude"));
}

#[test]
fn haas15_options_are_private_and_verbatim_is_default() {
    let opts = TranscribeOptions {
        voiceprint: Some("private-enrollment".into()),
        ..Default::default()
    };
    assert_eq!(opts.transcript_mode, TranscriptMode::Verbatim);
    assert!(!opts.streaming);
    assert!(!format!("{opts:?}").contains("private-enrollment"));
}

#[test]
fn haas15_focus_and_intended_with_keywords() {
    let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(model) = model() else { return };
    let (samples, rate) = audio();
    // Synthetic unit vector [1.0, 0.0, ...], independent of the test speaker.
    let mut opts = TranscribeOptions {
        transcript_mode: TranscriptMode::Intended,
        voiceprint: Some(format!("AACAPw{}", "A".repeat(1018))),
        keywords: Some("Anthropic=アンソロピック".into()),
        ..Default::default()
    };
    model
        .transcribe(&samples, rate, &opts)
        .expect("valid synthetic voiceprint");
    opts.streaming = true;
    model
        .transcribe(&samples, rate, &opts)
        .expect("streaming with voiceprint, intended mode and vocabulary");
    opts.streaming = false;
    for invalid in [String::new(), "A".repeat(1024), "!".repeat(1024)] {
        opts.voiceprint = Some(invalid);
        let error = model
            .transcribe(&samples, rate, &opts)
            .map(drop)
            .expect_err("invalid voiceprint must never transcribe all speakers");
        assert_eq!(error.option.as_deref(), Some("voiceprint"));
        assert!(!error.message.contains("AAAA"));
        assert!(!error.message.contains('!'));
    }
}

#[test]
fn streaming_preview_then_full_recording() {
    let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(model) = model() else { return };
    let (samples, rate) = audio();
    let preview = TranscribeOptions {
        streaming: true,
        ..Default::default()
    };
    let text = model
        .transcribe(&samples, rate, &preview)
        .expect("streaming transcription");
    assert!(!text.trim().is_empty());
    let text = model
        .transcribe(&samples, rate, &TranscribeOptions::default())
        .expect("full recording after preview");
    assert!(text.contains("アンソロピック"));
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
