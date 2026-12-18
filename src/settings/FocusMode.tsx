import { useEffect, useRef, useState } from "react";
import { TauriEvent } from "@tauri-apps/api/event";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { Mic, Trash2 } from "lucide-react";
import { commands, type FocusStatus, type Result } from "../bindings";
import { Row, Switch, useSubscription } from "./shared";
import { native, perform, useSettings } from "./store";

const MAX_SECONDS = 15;

async function runFocus<T>(
  command: () => Promise<Result<T, string>>,
  isCurrent = () => true,
) {
  const { report } = useSettings.getState();
  try {
    const result = await command();
    if (result.status === "ok") return result.data;
    if (isCurrent()) report(result.error);
  } catch {
    if (isCurrent())
      report("フォーカスモードの操作に失敗しました。もう一度お試しください。");
  }
}

export function FocusMode() {
  const { settings, permissions, setPage, refresh, report } = useSettings();
  const [status, setStatus] = useState<FocusStatus>();
  const [view, setView] = useState<"controls" | "enroll" | "delete">(
    "controls",
  );
  const [pending, setPending] = useState(native ? "声紋を確認しています…" : "");
  const request = useRef(0);

  const load = async () => {
    const id = ++request.current;
    const result = await runFocus(commands.getFocusStatus);
    if (id !== request.current) return;
    setStatus(result);
    setPending("");
  };
  useEffect(() => {
    if (native) void load();
    return () => {
      ++request.current;
    };
  }, []);

  const update = async (
    command: () => Promise<Result<null, string>>,
    progress: string,
    success?: string,
  ) => {
    const id = request.current;
    setView("controls");
    setPending(progress);
    useSettings.setState({ message: null });
    const result = await runFocus(command);
    if (result === null && success) report(success, false);
    await perform(refresh, "設定を更新できませんでした。");
    if (id === request.current) await load();
  };

  const disabled = !!pending || view !== "controls";
  const enabled = settings.focus_enabled ?? false;
  const registered = status?.registered;
  return (
    <>
      <Row
        title="フォーカスモード"
        description="登録した自分の声を優先して書き起こします。ほかの人の声が入ったり、自分の言葉が抜けたりすることがあります。"
      >
        <Switch
          label="フォーカスモード"
          checked={enabled}
          disabled={disabled || (!registered && !enabled)}
          onChange={(value) =>
            void update(
              () => commands.changeFocusEnabledSetting(value),
              "設定を保存しています…",
            )
          }
        />
      </Row>
      <div className="p-4 space-y-3">
        {pending ? (
          <p className="description" role="status">
            {pending}
          </p>
        ) : !status && native ? (
          <button
            onClick={() => {
              useSettings.setState({ message: null });
              setPending("声紋を確認しています…");
              void load();
            }}
          >
            声紋の状態を再確認
          </button>
        ) : view === "delete" ? (
          <div className="confirmation">
            <p>
              キーチェーンから声紋を削除し、フォーカスモードをオフにしますか？
            </p>
            <div className="flex gap-2 mt-3">
              <button onClick={() => setView("controls")}>戻る</button>
              <button
                className="danger"
                onClick={() =>
                  void update(
                    commands.deleteVoiceprint,
                    "声紋を削除しています…",
                    "声紋を削除しました。",
                  )
                }
              >
                削除する
              </button>
            </div>
          </div>
        ) : view === "enroll" ? (
          <Enrollment
            onCancel={() => setView("controls")}
            onFinish={(id) =>
              void update(
                () => commands.finishFocusRecording(id),
                "声紋を登録しています…",
                "声紋を登録し、フォーカスモードをオンにしました。",
              )
            }
          />
        ) : (
          <>
            <div className="flex flex-wrap items-center gap-2">
              <span className="mr-auto">
                {registered ? "声紋を登録済み" : "声紋は未登録です"}
              </span>
              {permissions.microphone !== "granted" && native ? (
                <button onClick={() => setPage("general")}>
                  マイクの権限を確認
                </button>
              ) : status && !status.model_ready ? (
                <button
                  onClick={() =>
                    void update(
                      commands.prepareFocusModel,
                      "声紋登録用モデルを取得しています…",
                    )
                  }
                >
                  声紋登録用モデルを取得（約51 MB）
                </button>
              ) : (
                <button
                  className={registered ? "" : "primary"}
                  onClick={() => setView("enroll")}
                >
                  <Mic size={14} />
                  {registered ? "声を再登録" : "声を登録"}
                </button>
              )}
              {registered && (
                <button className="danger" onClick={() => setView("delete")}>
                  <Trash2 size={14} />
                  声紋を削除
                </button>
              )}
            </div>
            <p className="description">
              登録用の録音は保存せず、声紋だけをこのMacのキーチェーンに保存します。
            </p>
          </>
        )}
      </div>
    </>
  );
}

function Enrollment({
  onCancel,
  onFinish,
}: {
  onCancel: () => void;
  onFinish: (sessionId: number) => void;
}) {
  const microphone = useSettings((state) => state.settings.selected_microphone);
  const [pending, setPending] = useState(false);
  const [seconds, setSeconds] = useState<number | null>(null);
  const session = useRef<number | null>(null);
  const discard = () => {
    const id = session.current;
    session.current = null;
    if (id !== null) void runFocus(() => commands.cancelFocusRecording(id));
  };
  const cancel = () => {
    discard();
    onCancel();
  };
  const finish = () => {
    const id = session.current;
    if (id === null || seconds === null) return;
    session.current = null;
    onFinish(id);
  };
  useEffect(() => {
    const leave = () => {
      if (session.current !== null) cancel();
    };
    const checkVisibility = () => {
      if (document.hidden) leave();
    };
    window.addEventListener("blur", leave);
    document.addEventListener("visibilitychange", checkVisibility);
    return () => {
      window.removeEventListener("blur", leave);
      document.removeEventListener("visibilitychange", checkVisibility);
      discard();
    };
  }, []);
  useSubscription(
    () => getCurrentWindow().listen(TauriEvent.WINDOW_CLOSE_REQUESTED, cancel),
    [],
  );

  const start = async () => {
    if (session.current !== null) return;
    const id = crypto.getRandomValues(new Uint32Array(1))[0];
    session.current = id;
    setPending(true);
    useSettings.setState({ message: null });
    const result = await runFocus(
      () => commands.startFocusRecording(id, microphone ?? null),
      () => session.current === id,
    );
    if (session.current !== id) {
      // Cancellation may have reached the backend before it received start.
      if (result === null)
        void runFocus(() => commands.cancelFocusRecording(id));
      return;
    }
    setPending(false);
    if (result !== null) {
      session.current = null;
      return;
    }
    setSeconds(0);
  };

  const recording = seconds !== null;
  useEffect(() => {
    if (!recording) return;
    const startTime = performance.now();
    const timer = window.setInterval(() => {
      const elapsed = Math.floor((performance.now() - startTime) / 1000);
      if (elapsed >= MAX_SECONDS) finish();
      else setSeconds(elapsed);
    }, 200);
    return () => window.clearInterval(timer);
  }, [recording]);

  return (
    <>
      <p className="description">
        マイク ·{" "}
        {!microphone || microphone === "default"
          ? "システムのデフォルト"
          : microphone}
      </p>
      <p>静かな場所で、次の文を一人で10秒ほどかけて読んでください。</p>
      <p className="leading-relaxed">
        「今日は朝からよく晴れています。午後は駅前の図書館で本を借りて、帰りに公園を少し散歩する予定です。」
      </p>
      <p className="description">
        {MAX_SECONDS}
        秒で自動登録し、フォーカスモードをオンにします。登録中はライブ表示を休止します。画面を離れると録音を中止します。
      </p>
      {recording && (
        <progress
          aria-label="声紋登録の録音時間"
          max={MAX_SECONDS}
          value={seconds}
        />
      )}
      <div className="flex flex-wrap items-center gap-2">
        <button onClick={cancel}>
          {recording || pending ? "中止" : "戻る"}
        </button>
        {recording ? (
          <>
            <button className="primary" disabled={seconds < 1} onClick={finish}>
              録音を終了して登録
            </button>
            <span className="mono accent" role="timer">
              録音中 {seconds} / {MAX_SECONDS} 秒
            </span>
          </>
        ) : (
          <button
            className="primary"
            disabled={pending}
            onClick={() => void start()}
          >
            <Mic size={14} />
            {pending ? "録音を準備しています…" : "録音を開始"}
          </button>
        )}
      </div>
    </>
  );
}
