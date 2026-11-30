import { useCallback, useEffect, useRef, useState } from "react";
import { Check, Mic, RefreshCw } from "lucide-react";
import { commands, events, type AudioDevice } from "../bindings";
import { Group, Row, Switch, useSubscription } from "./shared";
import { native, perform, unwrap, useSettings } from "./store";

export function Microphone() {
  const { settings, change } = useSettings();
  const [devices, setDevices] = useState<AudioDevice[]>([]);
  const [selected, setSelected] = useState(
    settings.selected_microphone ?? "default",
  );
  const [levels, setLevels] = useState<number[]>(Array(16).fill(0));
  const [recording, setRecording] = useState(false);
  const [loading, setLoading] = useState(false);
  const request = useRef(0);
  const refresh = useCallback(async () => {
    const id = ++request.current;
    setLoading(true);
    await perform(async () => {
      const [available, selection] = await Promise.all([
        commands.getAvailableMicrophones(),
        commands.getSelectedMicrophone(),
      ]);
      if (id === request.current) {
        setDevices(unwrap(available));
        setSelected(unwrap(selection));
      }
    }, "マイクの一覧を取得できませんでした。マイクの権限を確認してください。");
    if (id === request.current) setLoading(false);
  }, []);
  useEffect(() => {
    if (native)
      void perform(
        async () =>
          setRecording(
            (await commands.getOverlayState()).state === "recording",
          ),
        "録音状態を確認できませんでした。",
      );
  }, []);
  useEffect(() => {
    void refresh();
    window.addEventListener("focus", refresh);
    return () => {
      request.current += 1;
      window.removeEventListener("focus", refresh);
    };
  }, [refresh]);
  useEffect(
    () => setSelected(settings.selected_microphone ?? "default"),
    [settings.selected_microphone],
  );
  useSubscription(
    () => events.micLevel.listen(({ payload }) => setLevels(payload)),
    [],
  );
  useSubscription(
    () =>
      events.overlayStatePayload.listen(({ payload }) => {
        setRecording(payload.state === "recording");
        if (payload.state !== "recording") setLevels(Array(16).fill(0));
      }),
    [],
  );
  const gainDevice =
    selected === "default"
      ? (devices.find((device) => device.is_default)?.default_device_name ??
        null)
      : selected;
  return (
    <div className="space-y-6">
      <Group label="入力デバイス">
        <div className="setting-row">
          <p className="description">使用するマイクを選んでください。</p>
          <button
            className="icon-button"
            aria-label="マイクの一覧を更新"
            disabled={loading}
            onClick={() => void refresh()}
          >
            <RefreshCw size={15} className={loading ? "spin" : ""} />
          </button>
        </div>
        {(devices.length
          ? devices
          : [
              {
                index: "default",
                name: "システムのデフォルト",
                is_default: true,
              },
            ]
        ).map((device) => {
          const value = device.is_default ? "default" : device.name;
          return (
            <button
              className="device-row"
              key={device.index}
              aria-pressed={selected === value}
              onClick={async () => {
                if (await change(() => commands.setSelectedMicrophone(value)))
                  setSelected(value);
              }}
            >
              <Mic size={17} />
              <span className="flex-1 text-left">
                {device.is_default ? "システムのデフォルト" : device.name}
              </span>
              {selected === value && <Check size={16} className="accent" />}
            </button>
          );
        })}
        {settings.selected_microphone &&
          !devices.some(
            (device) => device.name === settings.selected_microphone,
          ) && (
            <p className="p-4 description">
              選択中のマイク「{settings.selected_microphone}
              」は接続されていません。
            </p>
          )}
      </Group>
      <InputGain key={gainDevice} device={gainDevice} />
      <Group label="入力レベル">
        <div className="p-4 space-y-3">
          <div className="flex justify-between description">
            <span>
              {recording ? "録音中の入力" : "録音を始めるとレベルを表示します"}
            </span>
            <span className="mono">
              {recording ? `${Math.round(Math.max(0, ...levels) * 100)}%` : "—"}
            </span>
          </div>
          <div
            className="meter"
            role="meter"
            aria-label="マイク入力レベル"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(Math.max(0, ...levels) * 100)}
          >
            {levels.map((level, index) => (
              <span
                key={index}
                style={{
                  opacity: recording
                    ? 0.2 + Math.min(1, Math.max(0, level)) * 0.8
                    : 0.15,
                }}
              />
            ))}
          </div>
        </div>
      </Group>
      <Group label="録音時の動作">
        <Row
          title="他の音をミュート"
          description="録音中、このMacの出力音声をミュートします。"
        >
          <Switch
            label="録音中に他の音をミュート"
            checked={settings.mute_while_recording ?? false}
            onChange={(value) =>
              void change(() => commands.changeMuteWhileRecordingSetting(value))
            }
          />
        </Row>
        <Row title="効果音" description="録音の開始と終了を音で知らせます。">
          <Switch
            label="効果音"
            checked={settings.audio_feedback ?? true}
            onChange={(value) =>
              void change(() => commands.changeAudioFeedbackSetting(value))
            }
          />
        </Row>
      </Group>
    </div>
  );
}

function InputGain({ device }: { device: string | null }) {
  const settings = useSettings((state) => state.settings);
  const savedGain = device ? settings.microphone_gains_db?.[device] : undefined;
  const [draft, setDraft] = useState<number | null>(null);
  const pending = useRef<number | null>(null);
  const saving = useRef(false);
  const gain = draft ?? (typeof savedGain === "number" ? savedGain : 0);
  const gainLabel = `${gain > 0 ? "+" : ""}${gain} dB`;
  const disabled = !device;

  const save = async (value: number) => {
    if (!device) return;
    setDraft(value);
    pending.current = value;
    if (saving.current) return;
    saving.current = true;
    const { refresh, report } = useSettings.getState();
    do {
      // Coalesce rapid slider changes while a settings write is in flight.
      while (pending.current !== null) {
        const next = pending.current;
        pending.current = null;
        try {
          unwrap(await commands.setMicrophoneGain(device, next));
        } catch {
          report("入力ゲインを保存できませんでした。");
        }
      }
      await refresh().catch(() => report("設定を再読み込みできませんでした。"));
    } while (pending.current !== null);
    saving.current = false;
    setDraft(null);
  };

  return (
    <Group label="入力ゲイン">
      <div className="p-4 space-y-3">
        <div className="flex justify-between items-center">
          <output htmlFor="microphone-gain" className="mono accent">
            {gainLabel}
          </output>
          <button
            type="button"
            disabled={disabled || gain === 0}
            onClick={() => void save(0)}
          >
            0 dB に戻す
          </button>
        </div>
        <input
          id="microphone-gain"
          aria-label="入力ゲイン"
          aria-valuetext={gainLabel}
          type="range"
          min={-20}
          max={20}
          step={1}
          value={gain}
          disabled={disabled}
          onChange={(event) => void save(Number(event.currentTarget.value))}
        />
        <p className="description">マイクごとに保存されます。</p>
      </div>
    </Group>
  );
}
