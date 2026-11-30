import { Channel } from "@tauri-apps/api/core";
import { TauriEvent } from "@tauri-apps/api/event";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { Fragment, useEffect, useRef, useState } from "react";
import { RotateCcw } from "lucide-react";
import { commands, events, type HandyKeysEvent } from "../bindings";
import { Group, Keycaps, Row, Switch, useSubscription } from "./shared";
import { perform, unwrap, useSettings } from "./store";

const bindings = [
  {
    id: "push_to_talk",
    title: "押している間だけ録音",
    description:
      "キーを離すと認識して入力します。300ms未満の押下は破棄します。",
    default: "fn",
  },
  {
    id: "hands_free",
    title: "ハンズフリー",
    description: "一度押すと録音開始、もう一度押すと停止します。",
    default: "fn+space",
  },
  {
    id: "cancel",
    title: "キャンセル",
    description: "録音を破棄します。録音中のみ有効です。",
    default: "escape",
  },
];
export function Shortcuts() {
  const { settings, refresh, report, change, busy } = useSettings();
  const [recording, setRecording] = useState<string | null>(null);
  const [candidate, setCandidate] = useState("");
  const [pending, setPending] = useState(false);
  const active = useRef(false);
  const starting = useRef(false);
  const closedWhileStarting = useRef(false);
  const mounted = useRef(true);
  const captured = useRef("");
  const [released, setReleased] = useState(false);
  const clearRecording = () => {
    active.current = false;
    captured.current = "";
    setRecording(null);
    setCandidate("");
    setReleased(false);
  };
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      if (active.current) {
        active.current = false;
        void commands.stopHandyKeysRecording().catch(() => undefined);
      }
    };
  }, []);
  useSubscription(
    () =>
      getCurrentWindow().listen(TauriEvent.WINDOW_CLOSE_REQUESTED, () => {
        closedWhileStarting.current = starting.current;
        clearRecording();
      }),
    [],
  );
  useSubscription(
    () =>
      events.secureInputChanged.listen(({ payload }) => {
        if (payload.enabled && (active.current || payload.recorder_blocked)) {
          report(
            "セキュア入力が有効です。パスワード入力欄を閉じてから、キーを記録してください。",
          );
          if (active.current) void stop();
        }
      }),
    [],
  );
  const stop = async () => {
    if (!active.current) return;
    const stopped = await perform(
      async () => unwrap(await commands.stopHandyKeysRecording()),
      "キーの記録を終了できませんでした。もう一度中止してください。",
    );
    if (stopped) clearRecording();
  };
  const start = async (id: string) => {
    if (starting.current || active.current) return;
    starting.current = true;
    closedWhileStarting.current = false;
    setPending(true);
    const onKey = new Channel<HandyKeysEvent>((payload) => {
      if (!active.current) return;
      // Key-up can contain only the remaining modifiers, including after Fn.
      if (payload.is_key_down && payload.hotkey_string) {
        captured.current = payload.hotkey_string;
        setCandidate(payload.hotkey_string);
        setReleased(false);
      }
      if (
        !payload.is_key_down &&
        captured.current &&
        payload.modifiers.length === 0
      )
        setReleased(true);
    });
    const success = await perform(
      async () => unwrap(await commands.startHandyKeysRecording(onKey)),
      "キーを記録できません。アクセシビリティ権限とセキュア入力の状態を確認してください。",
    );
    if (!mounted.current || closedWhileStarting.current) {
      if (success)
        await commands.stopHandyKeysRecording().catch(() => undefined);
    } else if (success) {
      active.current = true;
      setRecording(id);
      setCandidate("");
      captured.current = "";
      setReleased(false);
    }
    starting.current = false;
    if (mounted.current) setPending(false);
  };
  const save = async () => {
    if (!recording || !candidate || !released) return;
    setPending(true);
    const success = await perform(async () => {
      const result = unwrap(await commands.changeBinding(recording, candidate));
      if (!result.success) {
        report(
          result.error?.includes("conflict")
            ? "この組み合わせは他の操作で使用されています。別のキーを指定してください。"
            : "キーを設定できませんでした。別の組み合わせをお試しください。",
        );
        return;
      }
      await refresh();
      await stop();
    }, "キーを保存できませんでした。別の組み合わせをお試しください。");
    if (!success) await refresh().catch(() => undefined);
    setPending(false);
  };
  return (
    <div className="space-y-6">
      <Group label="キーの割り当て">
        {bindings.map((binding) => (
          <Fragment key={binding.id}>
            <div className="shortcut-row">
              <div className="flex-1 min-w-0">
                <div>{binding.title}</div>
                {binding.id === "push_to_talk" && (
                  <p className="mono description mt-1">Push-to-Talk</p>
                )}
                <p className="description mt-1">{binding.description}</p>
              </div>
              <div className="flex items-center gap-2">
                <button
                  aria-label={`${binding.title}のキーを記録`}
                  disabled={recording !== null || pending}
                  onClick={() => void start(binding.id)}
                >
                  <Keycaps
                    combination={
                      settings.bindings?.[binding.id]?.current_binding ??
                      binding.default
                    }
                  />
                </button>
                <button
                  className="icon-button"
                  aria-label={`${binding.title}を既定に戻す`}
                  disabled={recording !== null || pending}
                  onClick={() =>
                    void perform(async () => {
                      const response = unwrap(
                        await commands.resetBinding(binding.id),
                      );
                      if (!response.success)
                        throw new Error(response.error ?? "");
                      await refresh();
                    }, "既定のキーに戻せませんでした。他の割り当てと重複していないか確認してください。")
                  }
                >
                  <RotateCcw size={14} />
                </button>
              </div>
            </div>
            {binding.id === "hands_free" && (
              <Row
                title="Push-to-Talk キーの 2 回押しでも開始"
                description="短く 2 回押すと録音を続けます。もう一度押すと停止します。"
              >
                <Switch
                  label="Push-to-Talk キーの 2 回押しでも開始"
                  checked={settings.ptt_double_tap_hands_free ?? true}
                  disabled={busy || recording !== null || pending}
                  onChange={(value) =>
                    void change(() =>
                      commands.changePttDoubleTapHandsFreeSetting(value),
                    )
                  }
                />
              </Row>
            )}
          </Fragment>
        ))}
      </Group>
      {recording && (
        <Group label="新しい組み合わせを記録">
          <div className="p-5 space-y-4" role="status">
            <p>使いたいキーを押して、すべて離してください。</p>
            <div className="capture">
              {candidate ? (
                <Keycaps combination={candidate} />
              ) : (
                <span className="description">キー入力を待っています…</span>
              )}
            </div>
            <div className="flex justify-end gap-2">
              <button disabled={pending} onClick={() => void stop()}>
                中止
              </button>
              <button
                className="primary"
                disabled={!candidate || !released || pending}
                onClick={() => void save()}
              >
                この組み合わせを使う
              </button>
            </div>
          </div>
        </Group>
      )}
      <p className="description">
        キー表示をクリックすると変更できます。単独のfnキーも記録できます。
      </p>
    </div>
  );
}
