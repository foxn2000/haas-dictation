//! Serializes keyboard, overlay, tray and CLI recording controls.
use crate::actions::ACTION_MAP;
use crate::managers::audio::AudioRecordingManager;
use crate::settings::get_settings;
use crate::{overlay, utils};
use std::collections::HashSet;
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Manager};

const MIN_PTT: Duration = Duration::from_millis(300);
const DOUBLE_TAP_WINDOW: Duration = Duration::from_millis(400);
fn discard_short_press(held: Duration) -> bool {
    held < MIN_PTT
}

#[derive(Debug, PartialEq, Eq)]
enum Stage {
    Idle,
    Recording {
        binding: String,
        hands_free: bool,
        pressed_at: Instant,
        double_tap_deadline: Option<Instant>,
    },
    Processing,
}
#[derive(Debug, PartialEq, Eq)]
enum Effect {
    Start(String),
    Stop(String),
    Cancel,
    Lock,
}

impl Stage {
    fn input(
        &mut self,
        binding: &str,
        pressed: bool,
        double_tap_enabled: bool,
        at: Instant,
    ) -> Option<Effect> {
        match self {
            Self::Idle if pressed => {
                *self = Self::Recording {
                    binding: binding.into(),
                    hands_free: binding == "hands_free",
                    pressed_at: at,
                    double_tap_deadline: None,
                };
                Some(Effect::Start(binding.into()))
            }
            Self::Recording {
                hands_free,
                double_tap_deadline,
                ..
            } if pressed
                && !*hands_free
                && (binding == "hands_free"
                    || (binding == "push_to_talk"
                        && double_tap_enabled
                        && double_tap_deadline.is_some_and(|deadline| at < deadline))) =>
            {
                // Promote the same take, preserving audio (also handles Fn then Fn+Space).
                *hands_free = true;
                *double_tap_deadline = None;
                Some(Effect::Lock)
            }
            Self::Recording {
                binding: active,
                hands_free,
                pressed_at,
                double_tap_deadline,
            } => {
                let finish = if *hands_free {
                    pressed
                        && (binding == "hands_free"
                            || (double_tap_enabled && binding == "push_to_talk"))
                } else {
                    binding == active && !pressed && double_tap_deadline.is_none()
                };
                if !finish {
                    return None;
                }
                let discard =
                    !*hands_free && discard_short_press(at.saturating_duration_since(*pressed_at));
                if discard && double_tap_enabled {
                    *double_tap_deadline = Some(at + DOUBLE_TAP_WINDOW);
                    return None;
                }
                let active = active.clone();
                *self = if discard {
                    Self::Idle
                } else {
                    Self::Processing
                };
                Some(if discard {
                    Effect::Cancel
                } else {
                    Effect::Stop(active)
                })
            }
            _ => None,
        }
    }
    fn deadline(&self) -> Option<Instant> {
        match self {
            Self::Recording {
                double_tap_deadline,
                ..
            } => *double_tap_deadline,
            _ => None,
        }
    }
    fn tick(&mut self, now: Instant) -> Option<Effect> {
        if self.deadline().is_some_and(|deadline| now >= deadline) {
            *self = Self::Idle;
            Some(Effect::Cancel)
        } else {
            None
        }
    }
}

enum Command {
    Input {
        binding: String,
        pressed: bool,
        at: Instant,
    },
    StartHandsFree,
    Cancel,
    Finished,
}

pub struct TranscriptionCoordinator {
    tx: mpsc::Sender<Command>,
}
pub fn is_transcribe_binding(id: &str) -> bool {
    matches!(id, "push_to_talk" | "hands_free")
}

impl TranscriptionCoordinator {
    pub fn new(app: AppHandle) -> Self {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut stage = Stage::Idle;
            let mut held = HashSet::new();
            loop {
                let command = if let Some(deadline) = stage.deadline() {
                    rx.recv_timeout(deadline.saturating_duration_since(Instant::now()))
                } else {
                    rx.recv().map_err(|_| mpsc::RecvTimeoutError::Disconnected)
                };
                let effect = match command {
                    Err(mpsc::RecvTimeoutError::Timeout) => stage.tick(Instant::now()),
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    Ok(command) => match command {
                        Command::Input {
                            binding,
                            pressed,
                            at,
                        } => {
                            if pressed && !held.insert(binding.clone()) {
                                continue;
                            }
                            if !pressed {
                                held.remove(&binding);
                            }
                            // A queued late press must start a new take after the old one is cancelled.
                            if stage.tick(at) == Some(Effect::Cancel) {
                                utils::perform_cancel(&app);
                            }
                            stage.input(
                                &binding,
                                pressed,
                                get_settings(&app).ptt_double_tap_hands_free,
                                at,
                            )
                        }
                        Command::StartHandsFree if stage == Stage::Idle => {
                            stage.input("hands_free", true, false, Instant::now())
                        }
                        Command::StartHandsFree => None,
                        Command::Cancel => {
                            // Stay busy until the async transcription has drained.
                            if stage != Stage::Processing {
                                stage = Stage::Idle;
                            }
                            Some(Effect::Cancel)
                        }
                        Command::Finished => {
                            stage = Stage::Idle;
                            None
                        }
                    },
                };
                match effect {
                    Some(Effect::Start(binding)) => {
                        let audio = app.state::<Arc<AudioRecordingManager>>();
                        if audio.is_recording() {
                            // A voice enrollment owns the microphone independently
                            // of the dictation hotkeys.
                            stage = Stage::Idle;
                            continue;
                        }
                        ACTION_MAP[&binding].start(&app, &binding, "");
                        if !audio.is_recording_for(&binding) {
                            stage = Stage::Idle;
                        }
                    }
                    Some(Effect::Stop(binding)) => ACTION_MAP[&binding].stop(&app, &binding, ""),
                    Some(Effect::Cancel) => utils::perform_cancel(&app),
                    Some(Effect::Lock) => overlay::set_hands_free(&app),
                    None => {}
                }
            }
        });
        Self { tx }
    }
    pub fn send_input(&self, binding: &str, _hotkey: &str, pressed: bool) {
        self.send(Command::Input {
            binding: binding.into(),
            pressed,
            at: Instant::now(),
        });
    }
    pub fn send_external_input(&self, _binding: &str, _source: &str) {
        // External edges always toggle and are not physical held keys.
        self.send_input("hands_free", "", true);
        self.send_input("hands_free", "", false);
    }
    pub fn start_hands_free(&self) {
        self.send(Command::StartHandsFree);
    }
    pub fn cancel(&self) {
        self.send(Command::Cancel);
    }
    pub fn notify_processing_finished(&self) {
        self.send(Command::Finished);
    }
    fn send(&self, command: Command) {
        if self.tx.send(command).is_err() {
            log::warn!("Transcription coordinator closed");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ptt_discard_boundary_is_strictly_under_300_ms() {
        assert!(discard_short_press(Duration::ZERO));
        assert!(discard_short_press(Duration::from_millis(299)));
        assert!(!discard_short_press(Duration::from_millis(300)));
        assert!(!discard_short_press(Duration::from_secs(1)));
    }
    #[test]
    fn short_release_discards_and_long_release_transcribes() {
        let at = Instant::now();
        for (ms, expected) in [
            (299, Effect::Cancel),
            (300, Effect::Stop("push_to_talk".into())),
        ] {
            let mut stage = Stage::Idle;
            assert_eq!(
                stage.input("push_to_talk", true, false, at),
                Some(Effect::Start("push_to_talk".into()))
            );
            assert_eq!(
                stage.input("push_to_talk", false, false, at + Duration::from_millis(ms)),
                Some(expected)
            );
        }
    }
    #[test]
    fn fn_space_promotes_same_take_and_fn_release_does_not_stop_it() {
        let at = Instant::now();
        let mut stage = Stage::Idle;
        stage.input("push_to_talk", true, false, at);
        assert_eq!(
            stage.input("hands_free", true, false, at),
            Some(Effect::Lock)
        );
        assert_eq!(stage.input("push_to_talk", false, false, at), None);
        assert_eq!(stage.input("push_to_talk", true, false, at), None);
        assert_eq!(
            stage.input("hands_free", true, false, at),
            Some(Effect::Stop("push_to_talk".into()))
        );
        assert_eq!(stage, Stage::Processing);
        assert_eq!(stage.input("push_to_talk", true, false, at), None);
    }
    #[test]
    fn double_tap_locks_same_take_and_next_ptt_press_stops() {
        let at = Instant::now();
        let mut stage = Stage::Idle;
        assert_eq!(
            stage.input("push_to_talk", true, true, at),
            Some(Effect::Start("push_to_talk".into()))
        );
        let release = at + Duration::from_millis(100);
        assert_eq!(stage.input("push_to_talk", false, true, release), None);
        let second = release + Duration::from_millis(399);
        assert_eq!(
            stage.input("push_to_talk", true, true, second),
            Some(Effect::Lock)
        );
        assert_eq!(stage.deadline(), None);
        assert_eq!(
            stage.input(
                "push_to_talk",
                false,
                true,
                second + Duration::from_millis(10)
            ),
            None
        );
        assert_eq!(stage.tick(release + DOUBLE_TAP_WINDOW), None);
        assert_eq!(
            stage.input(
                "push_to_talk",
                true,
                true,
                second + Duration::from_millis(20)
            ),
            Some(Effect::Stop("push_to_talk".into()))
        );
        assert_eq!(stage, Stage::Processing);
    }

    #[test]
    fn short_tap_cancels_only_at_deadline() {
        let at = Instant::now();
        let mut stage = Stage::Idle;
        stage.input("push_to_talk", true, true, at);
        let release = at + Duration::from_millis(299);
        assert_eq!(stage.input("push_to_talk", false, true, release), None);
        let deadline = release + DOUBLE_TAP_WINDOW;
        assert_eq!(stage.deadline(), Some(deadline));
        // Duplicate releases cannot extend the window.
        assert_eq!(
            stage.input(
                "push_to_talk",
                false,
                true,
                release + Duration::from_millis(10)
            ),
            None
        );
        assert_eq!(stage.deadline(), Some(deadline));
        assert_eq!(stage.tick(deadline - Duration::from_millis(1)), None);
        assert_eq!(stage.tick(deadline), Some(Effect::Cancel));
        assert_eq!(stage, Stage::Idle);
        assert_eq!(stage.tick(deadline + Duration::from_millis(1)), None);
    }

    #[test]
    fn second_press_at_or_after_deadline_starts_new_take() {
        let at = Instant::now();
        for delay in [400, 401] {
            let mut stage = Stage::Idle;
            stage.input("push_to_talk", true, true, at);
            let release = at + Duration::from_millis(100);
            stage.input("push_to_talk", false, true, release);
            assert_eq!(
                stage.tick(release + DOUBLE_TAP_WINDOW),
                Some(Effect::Cancel)
            );
            let second = release + Duration::from_millis(delay);
            assert_eq!(
                stage.input("push_to_talk", true, true, second),
                Some(Effect::Start("push_to_talk".into()))
            );
            assert_eq!(stage.deadline(), None);
        }
    }

    #[test]
    fn long_ptt_press_stops_on_release_with_double_tap_enabled() {
        let at = Instant::now();
        for held in [MIN_PTT, Duration::from_secs(1)] {
            let mut stage = Stage::Idle;
            stage.input("push_to_talk", true, true, at);
            assert_eq!(
                stage.input("push_to_talk", false, true, at + held),
                Some(Effect::Stop("push_to_talk".into()))
            );
            assert_eq!(stage, Stage::Processing);
            assert_eq!(stage.deadline(), None);
        }
    }

    #[test]
    fn fn_space_promotion_can_be_stopped_by_ptt_when_enabled() {
        let at = Instant::now();
        let mut stage = Stage::Idle;
        stage.input("push_to_talk", true, true, at);
        assert_eq!(
            stage.input("hands_free", true, true, at),
            Some(Effect::Lock)
        );
        assert_eq!(stage.input("hands_free", false, true, at), None);
        assert_eq!(stage.input("push_to_talk", false, true, at), None);
        assert_eq!(
            stage.input("push_to_talk", true, true, at),
            Some(Effect::Stop("push_to_talk".into()))
        );
    }

    #[test]
    fn hands_free_binding_and_pending_tap_promotion_accept_ptt_stop() {
        let at = Instant::now();
        for pending_tap in [false, true] {
            let mut stage = Stage::Idle;
            if pending_tap {
                stage.input("push_to_talk", true, true, at);
                stage.input("push_to_talk", false, true, at);
                assert_eq!(
                    stage.input("hands_free", true, true, at),
                    Some(Effect::Lock)
                );
            } else {
                assert_eq!(
                    stage.input("hands_free", true, true, at),
                    Some(Effect::Start("hands_free".into()))
                );
            }
            assert_eq!(stage.tick(at + DOUBLE_TAP_WINDOW), None);
            assert_eq!(stage.input("push_to_talk", false, true, at), None);
            let active = if pending_tap {
                "push_to_talk"
            } else {
                "hands_free"
            };
            assert_eq!(
                stage.input("push_to_talk", true, true, at),
                Some(Effect::Stop(active.into()))
            );
        }
    }
}
