import { isTauri } from "@tauri-apps/api/core";
import { create } from "zustand";
import {
  commands,
  events,
  type OverlayStatePayload,
  type RewriteMode,
  type StreamTextEvent,
} from "../bindings";

interface OverlayStore {
  overlay: OverlayStatePayload;
  transcript: StreamTextEvent;
  rewriteMode: RewriteMode;
}

const emptyTranscript: StreamTextEvent = { committed: "", tentative: "" };

export const useOverlayState = create<OverlayStore>(() => ({
  overlay: { state: "idle", hands_free: false, message: null },
  transcript: emptyTranscript,
  rewriteMode: "off",
}));

export function connectOverlay() {
  if (!isTauri()) return () => {};

  let disposed = false;
  let revision = 0;
  let receivedRewriteMode = false;
  const unlisten: (() => void)[] = [];

  const receiveState = (overlay: OverlayStatePayload) => {
    const previous = useOverlayState.getState();
    const startsRecording =
      overlay.state === "recording" && previous.overlay.state !== "recording";
    useOverlayState.setState({
      overlay,
      // Retain the final preview during its exit fade, clearing on the next take.
      transcript: startsRecording ? emptyTranscript : previous.transcript,
    });
  };

  // Subscribe before fetching the snapshot so a late snapshot cannot undo an event.
  void Promise.allSettled([
    events.overlayStatePayload.listen(({ payload }) => {
      if (disposed) return;
      revision += 1;
      receiveState(payload);
    }),
    events.streamTextEvent.listen(({ payload }) => {
      if (
        !disposed &&
        useOverlayState.getState().overlay.state === "recording"
      ) {
        useOverlayState.setState({ transcript: payload });
      }
    }),
    events.settingsChanged.listen(({ payload: { setting, value } }) => {
      if (
        !disposed &&
        setting === "rewrite_mode" &&
        (value === "off" || value === "correct" || value === "restructure")
      ) {
        receivedRewriteMode = true;
        useOverlayState.setState({ rewriteMode: value });
      }
    }),
  ]).then((results) => {
    for (const result of results) {
      if (result.status === "fulfilled") {
        if (disposed) result.value();
        else unlisten.push(result.value);
      } else {
        console.error(
          "録音バーのイベントを購読できませんでした",
          result.reason,
        );
      }
    }
    if (disposed) return;
    const snapshotRevision = revision;
    void commands.getOverlayState().then(
      (overlay) => {
        if (!disposed && snapshotRevision === revision) receiveState(overlay);
      },
      (error: unknown) =>
        console.error("録音状態を取得できませんでした", error),
    );
    void commands.getRewriteMode().then(
      (rewriteMode) => {
        if (!disposed && !receivedRewriteMode) {
          useOverlayState.setState({ rewriteMode });
        }
      },
      () => {
        if (!disposed && !receivedRewriteMode) {
          console.error("書き換えモードを取得できませんでした");
        }
      },
    );
  });

  return () => {
    disposed = true;
    for (const stop of unlisten) stop();
  };
}
