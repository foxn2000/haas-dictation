import { useEffect, useState } from "react";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { writeText } from "@tauri-apps/plugin-clipboard-manager";
import { Copy } from "lucide-react";
import { create } from "zustand";
import {
  commands,
  type FileTranscription,
  type RewriteMode,
} from "../bindings";
import { Group, useSubscription } from "./shared";
import { perform, useSettings } from "./store";

const modes: { value: RewriteMode; label: string }[] = [
  { value: "off", label: "なし" },
  { value: "correct", label: "部分校正" },
  { value: "restructure", label: "再構築" },
];

// Keep the result and the running job when the user switches settings pages.
const useFileInput = create<{
  choosing: boolean;
  startedAt: number | null;
  fileName: string | null;
  multiple: boolean;
  result: FileTranscription | null;
}>(() => ({
  choosing: false,
  startedAt: null,
  fileName: null,
  multiple: false,
  result: null,
}));

async function transcribe(paths: string[]) {
  const [path] = paths;
  const { choosing, startedAt } = useFileInput.getState();
  if (!path || choosing || startedAt !== null || useSettings.getState().busy)
    return;

  useFileInput.setState({
    startedAt: Date.now(),
    fileName: path.split("/").pop() ?? path,
    multiple: paths.length > 1,
    result: null,
  });
  useSettings.setState({ message: null });
  try {
    await perform(async () => {
      const response = await commands.transcribeAudioFile(path);
      if (response.status === "error") {
        useSettings.getState().report(response.error);
      } else {
        useFileInput.setState({ result: response.data });
      }
    }, "音声を文字起こしできませんでした。");
  } finally {
    useFileInput.setState({ startedAt: null });
  }
}

async function chooseFile() {
  const { choosing, startedAt } = useFileInput.getState();
  if (choosing || startedAt !== null || useSettings.getState().busy) return;
  useFileInput.setState({ choosing: true });
  let path: string | null = null;
  try {
    await perform(async () => {
      const response = await commands.pickAudioFile();
      if (response.status === "error") {
        useSettings.getState().report(response.error);
      } else {
        path = response.data;
      }
    }, "ファイル選択画面を開けませんでした。");
  } finally {
    useFileInput.setState({ choosing: false });
  }
  if (path) await transcribe([path]);
}

export function FileInput() {
  const { settings, change } = useSettings();
  const { choosing, startedAt, fileName, multiple, result } = useFileInput();
  const [dragging, setDragging] = useState(false);
  const [now, setNow] = useState(Date.now);
  const disabled = choosing || startedAt !== null;

  useSubscription(
    () =>
      getCurrentWebview().onDragDropEvent(({ payload }) => {
        setDragging(payload.type === "enter" || payload.type === "over");
        if (payload.type === "drop") void transcribe(payload.paths);
      }),
    [],
  );

  useEffect(() => {
    if (startedAt === null) return;
    setNow(Date.now());
    const timer = window.setInterval(() => setNow(Date.now()), 1_000);
    return () => window.clearInterval(timer);
  }, [startedAt]);

  return (
    <div className="space-y-6">
      <Group label="書き換えモード">
        <div className="p-3 space-y-2">
          <div className="segments" role="group" aria-label="書き換えモード">
            {modes.map(({ value, label }) => (
              <button
                key={value}
                aria-pressed={(settings.rewrite_mode ?? "off") === value}
                disabled={disabled}
                onClick={() =>
                  void change(() => commands.setRewriteMode(value))
                }
              >
                {label}
              </button>
            ))}
          </div>
          <p className="description">この設定は録音時にも適用されます。</p>
        </div>
      </Group>

      <div className="space-y-2">
        <div className="file-drop" data-dragging={dragging && !disabled}>
          <p>音声ファイルをここにドロップ</p>
          <p className="description">
            WAV、MP3、M4A、AAC、FLAC、Ogg Vorbis、AIFF（2時間まで）
          </p>
          <button
            className="primary"
            disabled={disabled}
            onClick={() => void chooseFile()}
          >
            ファイルを選択
          </button>
        </div>
        {fileName && <p className="file-input-name">{fileName}</p>}
        {multiple && (
          <p className="description" role="status">
            先頭のファイルだけを処理します。
          </p>
        )}
        {startedAt !== null && (
          <p className="description mono" role="timer">
            処理中 · {Math.floor(Math.max(0, now - startedAt) / 1_000)} 秒経過
          </p>
        )}
      </div>

      {result && (
        <div className="space-y-2">
          <p className="description mono">
            音声の長さ {result.duration_seconds.toFixed(1)} 秒
          </p>
          {result.post_process_failed && (
            <p role="alert">書き換えに失敗しました。認識結果を表示します。</p>
          )}
          {result.history_save_failed && (
            <p role="alert">履歴に保存できませんでした。</p>
          )}
          <div className="file-input-results">
            {result.post_processed_text !== null && (
              <ResultText
                label="書き換え後"
                text={result.post_processed_text}
              />
            )}
            <ResultText label="認識結果" text={result.transcription_text} />
          </div>
        </div>
      )}
    </div>
  );
}

function ResultText({ label, text }: { label: string; text: string }) {
  return (
    <section className="group history-item">
      <div className="flex items-center justify-between gap-2 mb-2">
        <h2>{label}</h2>
        <button
          className="icon-button"
          aria-label={`${label}をコピー`}
          title="コピー"
          onClick={() =>
            void perform(async () => {
              await writeText(text);
              useSettings.getState().report("コピーしました。", false);
            }, "テキストをコピーできませんでした。テキストを選択してコピーしてください。")
          }
        >
          <Copy size={15} />
        </button>
      </div>
      <p className="history-text">{text}</p>
    </section>
  );
}
