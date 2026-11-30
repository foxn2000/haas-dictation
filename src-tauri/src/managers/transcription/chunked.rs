//! Batch recognition of the whole recording, cut at pauses for Haas.

use log::info;
use std::time::Instant;

use crate::audio_toolkit::{chunking::Chunker, EarshotVad};
use crate::engine_supervisor::{EngineError, Transcript};

pub(crate) fn decode_clip(
    audio: Vec<f32>,
    mut run: impl FnMut(Vec<f32>) -> Result<Transcript, EngineError>,
) -> Result<Vec<Transcript>, EngineError> {
    let mut chunker = Chunker::new(Box::new(|| Ok(Box::new(EarshotVad::new(0.5)?))));
    let mut chunks = chunker.push(audio);
    chunks.extend(chunker.finish());
    let mut transcripts = Vec::new();
    for chunk in chunks {
        let seconds = chunk.len() as f64 / 16_000.0;
        let started = Instant::now();
        transcripts.push(run(chunk)?);
        info!(
            "Decoded long-form chunk {} ({:.1}s of audio) in {:.2}s",
            transcripts.len(),
            seconds,
            started.elapsed().as_secs_f64()
        );
    }
    Ok(transcripts)
}
