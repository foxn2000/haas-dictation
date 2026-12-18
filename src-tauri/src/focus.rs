//! Haas-ja-v1.5 speaker enrollment. Only the Keychain stores the voiceprint.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(crate) use macos::*;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod macos {
    use base64::{engine::general_purpose::STANDARD, Engine};
    use once_cell::sync::OnceCell;
    use ort::{
        environment::Environment,
        session::{builder::AutoDevicePolicy, Session},
        value::TensorRef,
    };
    use security_framework::{
        item::{ItemClass, ItemSearchOptions},
        passwords::{delete_generic_password, get_generic_password, set_generic_password},
    };
    use std::sync::Arc;

    const SERVICE: &str = "dev.foxn2000.haas-dictation.focus";
    const ACCOUNT: &str = "haas-ja-v1.5";
    const ITEM_NOT_FOUND: i32 = -25300; // errSecItemNotFound
    const DIM: usize = 192;
    const INVALID: &str = "声紋の形式が正しくありません。もう一度声を登録してください。";

    // Never log underlying messages: they may contain data from the request.
    fn keychain_error(status: i32, message: &str) -> String {
        log::warn!("Focus Keychain operation failed (OSStatus {status})");
        message.into()
    }

    fn model_error<T>(error: ort::Error<T>, message: &str) -> String {
        log::warn!("Focus model operation failed ({:?})", error.code());
        message.into()
    }

    pub(crate) fn enroll(model: &[u8], samples: &[f32]) -> Result<(), String> {
        let bytes = extract_voiceprint(model, samples)?;
        set_generic_password(SERVICE, ACCOUNT, &bytes)
            .map_err(|e| keychain_error(e.code(), "キーチェーンに声紋を保存できませんでした。"))
    }

    pub(crate) fn load_voiceprint() -> Result<String, String> {
        let bytes = match get_generic_password(SERVICE, ACCOUNT) {
            Ok(bytes) => Some(bytes),
            Err(e) if e.code() == ITEM_NOT_FOUND => None,
            Err(e) => {
                return Err(keychain_error(
                    e.code(),
                    "キーチェーンから声紋を読み込めませんでした。",
                ))
            }
        };
        encode_voiceprint(bytes)
    }

    fn encode_voiceprint(bytes: Option<Vec<u8>>) -> Result<String, String> {
        let bytes = bytes.ok_or("先に自分の声を登録してください。")?;
        validate_voiceprint(&bytes)?;
        Ok(STANDARD.encode(bytes))
    }

    pub(crate) fn has_voiceprint() -> Result<bool, String> {
        // Status checks need only metadata, even if the stored bytes are corrupt.
        match ItemSearchOptions::new()
            .class(ItemClass::generic_password())
            .service(SERVICE)
            .account(ACCOUNT)
            .load_attributes(true)
            .search()
        {
            Ok(items) => Ok(!items.is_empty()),
            Err(e) if e.code() == ITEM_NOT_FOUND => Ok(false),
            Err(e) => Err(keychain_error(
                e.code(),
                "キーチェーンで声の登録状況を確認できませんでした。",
            )),
        }
    }

    pub(crate) fn delete_voiceprint() -> Result<(), String> {
        match delete_generic_password(SERVICE, ACCOUNT) {
            Ok(()) => Ok(()),
            Err(e) if e.code() == ITEM_NOT_FOUND => Ok(()),
            Err(e) => Err(keychain_error(
                e.code(),
                "キーチェーンから声紋を削除できませんでした。",
            )),
        }
    }

    fn validate_samples(samples: &[f32]) -> Result<(), String> {
        if !(8_000..=960_000).contains(&samples.len()) {
            return Err("0.5〜60秒の範囲で自分の声だけを録音してください。".into());
        }
        let (mut low, mut high) = (f32::INFINITY, f32::NEG_INFINITY);
        for &sample in samples {
            if !sample.is_finite() {
                return Err("録音データが不正です。もう一度録音してください。".into());
            }
            low = low.min(sample);
            high = high.max(sample);
        }
        // Ignore DC offset and variation smaller than a PCM16 quantization step.
        if high - low < 1.0 / 32_768.0 {
            return Err("録音が無音です。マイクを確認してもう一度録音してください。".into());
        }
        Ok(())
    }

    fn validate_voiceprint(bytes: &[u8]) -> Result<(), String> {
        let (values, rest) = bytes.as_chunks::<4>();
        if values.len() != DIM || !rest.is_empty() {
            return Err(INVALID.into());
        }
        // Match speech.cpp's acceptance check without rescaling the model output.
        let norm = values
            .iter()
            .map(|&word| f64::from(f32::from_le_bytes(word)).powi(2))
            .sum::<f64>()
            .sqrt();
        if !norm.is_finite() || (norm - 1.0).abs() > 1e-3 {
            return Err(INVALID.into());
        }
        Ok(())
    }

    pub(crate) fn extract_voiceprint(model: &[u8], samples: &[f32]) -> Result<Vec<u8>, String> {
        validate_samples(samples)?;

        // ort permits one environment per process. Sessions are short-lived so
        // enrollment does not keep a second neural network resident during ASR.
        static ENV: OnceCell<Environment> = OnceCell::new();
        let env = ENV
            .get_or_try_init(|| {
                ort::init()
                    .with_telemetry(false)
                    .with_logger(Arc::new(|_, _, _, _, _| {}))
                    .build()
            })
            .map_err(|e| model_error(e, "声紋の生成機能を初期化できませんでした。"))?;
        let mut session = Session::builder(env)
            .map_err(|e| model_error(e, "声紋の生成機能を初期化できませんでした。"))?
            .with_auto_device(AutoDevicePolicy::PreferCPU)
            .map_err(|e| model_error(e, "声紋の生成に CPU を使用できませんでした。"))?
            .commit_from_memory(model)
            .map_err(|e| model_error(e, "声紋の生成モデルを読み込めませんでした。"))?;
        let audio = TensorRef::from_array_view(([1, samples.len()], samples))
            .map_err(|_| "声の登録用の録音を読み込めませんでした。")?;
        let outputs = session.run(ort::inputs!["audio" => audio]).map_err(|e| {
            model_error(e, "声紋を生成できませんでした。もう一度録音してください。")
        })?;
        let (shape, values) = outputs
            .get("voiceprint")
            .ok_or(INVALID)?
            .try_extract_tensor::<f32>()
            .map_err(|_| INVALID)?;
        if **shape != [1, DIM as i64] {
            return Err(INVALID.into());
        }
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        validate_voiceprint(&bytes)?;
        Ok(bytes)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn tone(len: usize) -> Vec<f32> {
            (0..len)
                .map(|i| 0.1 * (i as f32 * std::f32::consts::TAU * 220.0 / 16_000.0).sin())
                .collect()
        }

        #[test]
        fn enrollment_requires_finite_varying_audio_within_duration_limits() {
            let mut samples = tone(960_001);
            assert!(validate_samples(&samples[..7_999]).is_err());
            assert!(validate_samples(&samples[..8_000]).is_ok());
            assert!(validate_samples(&samples[..960_000]).is_ok());
            assert!(validate_samples(&samples).is_err());
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                samples[0] = bad;
                assert!(validate_samples(&samples[..8_000]).is_err());
            }
            assert!(validate_samples(&[0.0; 8_000]).is_err());
            assert!(validate_samples(&[0.1; 8_000]).is_err());
        }

        #[test]
        fn encoding_requires_a_complete_unit_voiceprint() {
            assert!(encode_voiceprint(None).is_err());
            let mut bytes = vec![0u8; DIM * 4];
            for bad in [0.0, 0.5, 1.002, f32::NAN, f32::INFINITY] {
                bytes[..4].copy_from_slice(&bad.to_le_bytes());
                assert!(encode_voiceprint(Some(bytes.clone())).is_err());
            }
            bytes[..4].copy_from_slice(&1.0_f32.to_le_bytes());
            let text = encode_voiceprint(Some(bytes.clone())).unwrap();
            assert_eq!(text.len(), 1024);
            assert!(STANDARD.decode(text).unwrap() == bytes);
            bytes.push(0);
            assert!(encode_voiceprint(Some(bytes.clone())).is_err());
            bytes.truncate(DIM * 4 - 1);
            assert!(encode_voiceprint(Some(bytes)).is_err());
        }

        #[test]
        #[ignore = "requires HANDY_TEST_MODEL with an adjacent speaker.onnx"]
        fn local_speaker_onnx_accepts_repeated_enrollment_without_keychain() {
            let path = std::path::PathBuf::from(std::env::var_os("HANDY_TEST_MODEL").unwrap());
            let model = std::fs::read(path.with_file_name("speaker.onnx")).unwrap();
            for len in [8_000, 960_000] {
                let bytes = extract_voiceprint(&model, &tone(len)).unwrap();
                assert_eq!(bytes.len(), 768);
                assert_eq!(encode_voiceprint(Some(bytes)).unwrap().len(), 1024);
            }
        }
    }
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
pub(crate) use unsupported::*;

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
mod unsupported {
    const MESSAGE: &str = "声の登録は Apple シリコン搭載の Mac で利用できます。";

    pub(crate) fn enroll(_: &[u8], _: &[f32]) -> Result<(), String> {
        Err(MESSAGE.into())
    }

    pub(crate) fn load_voiceprint() -> Result<String, String> {
        Err(MESSAGE.into())
    }

    pub(crate) fn has_voiceprint() -> Result<bool, String> {
        Ok(false)
    }

    pub(crate) fn delete_voiceprint() -> Result<(), String> {
        Err(MESSAGE.into())
    }
}
