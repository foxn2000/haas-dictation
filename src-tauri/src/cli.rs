use clap::Parser;
use std::path::PathBuf;

#[derive(Parser, Debug, Clone, Default)]
#[command(name = "handy", about = "Handy - Speech to Text")]
pub struct CliArgs {
    /// Start with the main window hidden
    #[arg(long)]
    pub start_hidden: bool,

    /// Disable the system tray icon
    #[arg(long)]
    pub no_tray: bool,

    /// Toggle transcription on/off (sent to running instance)
    #[arg(long)]
    pub toggle_transcription: bool,

    /// Toggle transcription using the current rewrite mode (alias for --toggle-transcription)
    #[arg(long)]
    pub toggle_post_process: bool,

    /// Cancel the current operation (sent to running instance)
    #[arg(long)]
    pub cancel: bool,

    /// Enable debug mode with verbose logging
    #[arg(long)]
    pub debug: bool,

    /// Transcribe this WAV (16 kHz mono) headlessly and exit. Runs the same
    /// batch transcription path as the app — no mic, no silence removal, no
    /// download (the model must already be installed). Long audio is still
    /// chunked at pauses, as in the app.
    #[arg(short = 'f', long, value_name = "WAV")]
    pub transcribe_file: Option<PathBuf>,

    /// Model id to load for --transcribe-file (default: first catalog model).
    #[arg(long)]
    pub model: Option<String>,

    /// Hard-select the compute device for --transcribe-file by its registry
    /// index (see --list-devices). Omit to use the persisted accelerator
    /// setting.
    #[arg(long, value_name = "N")]
    pub device_index: Option<usize>,

    /// List the speech.cpp compute devices (with indices) and exit.
    #[arg(long)]
    pub list_devices: bool,

    /// List the available models (with ids) and exit. Pass an id to --model.
    /// Honors --json for machine-readable output.
    #[arg(long)]
    pub list_models: bool,

    /// Repeat the transcription N times (best_ms reports the fastest run).
    #[arg(long, value_name = "N")]
    pub repeat: Option<usize>,

    /// Emit --transcribe-file results as JSON.
    #[arg(long)]
    pub json: bool,
}

/// Run file/device/model commands without initializing desktop services.
pub(crate) fn run_headless(args: &CliArgs) -> i32 {
    match headless(args) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e:#}");
            1
        }
    }
}

struct CliLogger(env_filter::Filter);
impl log::Log for CliLogger {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        self.0.enabled(metadata)
    }
    fn log(&self, record: &log::Record<'_>) {
        if self.enabled(record.metadata()) {
            eprintln!("{} {}: {}", record.level(), record.target(), record.args());
        }
    }
    fn flush(&self) {}
}

fn headless(args: &CliArgs) -> anyhow::Result<i32> {
    use crate::engine_supervisor::{Backend, DeviceSelector, EngineSupervisor, LoadSpec};
    use crate::managers::model_capabilities::{CapabilityProber, Compatibility, GgufHeaderProber};
    use crate::managers::{
        model::{model_file_path_in, verify_catalog_model},
        transcription::{
            decode_clip, describe_compute_devices, join_chunks, post_process_transcription_text,
            resolve_gpu_device, run_options, select_transcribe_backend,
        },
    };
    use std::time::Instant;

    log::set_boxed_logger(Box::new(CliLogger(crate::build_console_filter())))
        .map_err(|e| anyhow::anyhow!("Cannot initialize CLI logging: {e}"))?;
    log::set_max_level(log::LevelFilter::Trace);
    let config: serde_json::Value = serde_json::from_str(include_str!("../tauri.conf.json"))?;
    let identifier = config["identifier"]
        .as_str()
        .ok_or_else(|| anyhow::anyhow!("Missing app identifier"))?;
    let data_dir = match crate::portable::data_dir() {
        Some(dir) => dir.clone(),
        None => dirs::data_dir()
            .ok_or_else(|| anyhow::anyhow!("Cannot locate app data directory"))?
            .join(identifier),
    };
    let settings = crate::settings::read_headless_settings(
        &data_dir.join(crate::settings::SETTINGS_STORE_PATH),
    )?;
    let models_dir = data_dir.join("models");
    let engine = EngineSupervisor::new(!crate::utils::is_windows_x64_emulated_on_arm64());
    if args.list_devices {
        println!("speech.cpp compute devices:");
        for device in describe_compute_devices(&engine)? {
            println!("  {device}");
        }
        if args.transcribe_file.is_none() {
            return Ok(0);
        }
    }
    let models: Vec<_> = crate::catalog::CATALOG
        .iter()
        .map(|descriptor| {
            let mut info = descriptor.model_info_on_disk(
                &models_dir,
                (descriptor.id == settings.selected_model)
                    .then_some(settings.selected_model_quant.as_deref())
                    .flatten(),
            );
            let path = model_file_path_in(&info, &models_dir).filter(|path| {
                GgufHeaderProber.probe_file(path).verdict == Compatibility::Compatible
            });
            info.path = path
                .as_ref()
                .and_then(|path| path.canonicalize().ok())
                .map(|path| path.to_string_lossy().into_owned());
            info.is_downloaded = path.is_some();
            info
        })
        .collect();
    if args.list_models {
        if args.json {
            println!("{}", serde_json::to_string_pretty(&models)?);
        } else {
            println!("Available models (✓ = installed):");
            for model in &models {
                println!(
                    "  {}  {}  {}",
                    if model.is_downloaded { "✓" } else { " " },
                    model.id,
                    model.name
                );
            }
        }
        if args.transcribe_file.is_none() {
            return Ok(0);
        }
    }
    let Some(wav) = &args.transcribe_file else {
        return Ok(0);
    };
    match hound::WavReader::open(wav) {
        Ok(reader) => {
            let spec = reader.spec();
            if spec.sample_rate != 16_000
                || spec.channels != 1
                || spec.bits_per_sample != 16
                || spec.sample_format != hound::SampleFormat::Int
            {
                eprintln!(
                    "error: expected 16 kHz mono 16-bit PCM WAV, got {} Hz / {} ch / {}-bit {:?}",
                    spec.sample_rate, spec.channels, spec.bits_per_sample, spec.sample_format
                );
                return Ok(2);
            }
        }
        Err(e) => {
            eprintln!("error: cannot open {}: {e}", wav.display());
            return Ok(2);
        }
    }
    let samples = crate::audio_toolkit::read_wav_samples(wav)?;
    let audio_secs = samples.len() as f64 / 16_000.0;
    let model_id = args
        .model
        .as_deref()
        .unwrap_or(crate::catalog::default_model_id());
    let model = models
        .iter()
        .find(|m| m.id == model_id)
        .ok_or_else(|| anyhow::anyhow!("Model not found: {model_id}"))?;
    anyhow::ensure!(model.is_downloaded, "Model not downloaded: {model_id}");
    let path = model_file_path_in(model, &models_dir)
        .ok_or_else(|| anyhow::anyhow!("Model file not found: {model_id}"))?;
    let quant = model
        .selected_quant
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("Model file is missing from the catalog: {model_id}"))?;
    let (path, stamp) = verify_catalog_model(model_id, quant, &path, None)?;
    let (backend, device) = match args.device_index {
        Some(index) => (Backend::Auto, DeviceSelector::Index(index)),
        None => (
            select_transcribe_backend(settings.transcribe_accelerator),
            resolve_gpu_device(
                settings.transcribe_accelerator,
                settings.transcribe_gpu_device.as_deref(),
            )
            .map(DeviceSelector::Key)
            .unwrap_or(DeviceSelector::Auto),
        ),
    };
    let requested_device = args
        .device_index
        .map(|idx| format!("index {idx}"))
        .unwrap_or_else(|| "settings".into());
    let load_start = Instant::now();
    engine.load_verified(
        LoadSpec {
            path,
            backend,
            device,
        },
        stamp,
    )?;
    let load_ms = load_start.elapsed().as_millis() as u64;
    // Unload even on an inference error, so Metal model teardown precedes exit.
    let result = (|| -> anyhow::Result<()> {
        let mut times_ms = Vec::new();
        let mut text = String::new();
        for _ in 0..args.repeat.unwrap_or(1).max(1) {
            let started = Instant::now();
            let mark = engine.cancel_mark();
            let options = run_options(&settings);
            let transcripts = decode_clip(samples.clone(), |pcm| {
                engine.transcribe_since(mark, pcm, options.clone())
            })?;
            text = post_process_transcription_text(join_chunks(transcripts), &settings);
            times_ms.push(started.elapsed().as_millis() as u64);
        }
        let best_ms = times_ms.iter().copied().min().unwrap_or(0);
        let rtf = if best_ms > 0 {
            audio_secs / (best_ms as f64 / 1000.0)
        } else {
            0.0
        };
        let bound_backend = engine.loaded().map(|info| info.backend);
        if args.json {
            println!(
                "{}",
                serde_json::json!({ "model": model_id, "requested_device": requested_device,
                "bound_backend": bound_backend, "audio_secs": audio_secs, "load_ms": load_ms,
                "transcribe_ms": times_ms, "best_ms": best_ms, "rtf": rtf, "text": text })
            );
        } else {
            println!(
                "model={} device={} backend={} audio={:.2}s load={}ms best={}ms rtf={:.2}x",
                model_id,
                requested_device,
                bound_backend.as_deref().unwrap_or("?"),
                audio_secs,
                load_ms,
                best_ms,
                rtf
            );
            println!("text: {text}");
        }
        Ok(())
    })();
    engine.unload().wait();
    result?;
    Ok(0)
}
