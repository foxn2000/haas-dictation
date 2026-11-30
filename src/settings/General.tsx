import { useState } from "react";
import { Check, ExternalLink } from "lucide-react";
import { commands } from "../bindings";
import { Group, Row, Switch } from "./shared";
import { perform, unwrap, useSettings } from "./store";

export function General() {
  const { settings, permissions, checkPermissions, change } = useSettings();
  const [requesting, setRequesting] = useState(false);
  const request = async (kind: "microphone" | "accessibility") => {
    setRequesting(true);
    await perform(async () => {
      unwrap(
        await (kind === "microphone"
          ? commands.requestMicrophoneAccess()
          : commands.requestAccessibilityAccess()),
      );
      await checkPermissions();
    }, "権限を要求できませんでした。システム設定の「プライバシーとセキュリティ」を確認してください。");
    setRequesting(false);
  };
  return (
    <div className="space-y-6">
      <Group label="権限">
        {(
          [
            ["microphone", "マイク", "音声を録音するために必要です。"],
            [
              "accessibility",
              "アクセシビリティ",
              "ショートカットとテキストの入力に必要です。",
            ],
          ] as const
        ).map(([key, title, description]) => (
          <Row key={key} title={title} description={description}>
            {(
              key === "microphone"
                ? permissions.microphone === "granted"
                : permissions.accessibility === true
            ) ? (
              <span className="accent flex items-center gap-1.5">
                <Check size={14} />
                許可済み
              </span>
            ) : (
              <div className="flex items-center gap-3">
                <span className="description">
                  {permissions[key] === null
                    ? "確認中"
                    : key === "microphone" &&
                        permissions.microphone === "restricted"
                      ? "制限あり"
                      : "未許可"}
                </span>
                <button disabled={requesting} onClick={() => void request(key)}>
                  {key === "microphone" &&
                  (permissions.microphone === "not_determined" ||
                    permissions.microphone === null)
                    ? "許可する"
                    : "システム設定を開く"}
                  <ExternalLink size={13} />
                </button>
              </div>
            )}
          </Row>
        ))}
      </Group>
      <p className="description">
        システム設定で許可を変更した後、このウィンドウに戻ると状態を更新します。
      </p>
      <Group label="起動と表示">
        <Row title="ログイン時に起動">
          <Switch
            label="ログイン時に起動"
            checked={settings.autostart_enabled ?? false}
            onChange={(value) =>
              void change(() => commands.changeAutostartSetting(value))
            }
          />
        </Row>
        <Row
          title="アイドル時に録音バーを表示"
          description="待機中も画面下に小さなバーを表示します。"
        >
          <Switch
            label="アイドル時に録音バーを表示"
            checked={settings.overlay_idle_visible ?? true}
            onChange={(value) =>
              void change(() => commands.changeOverlayIdleVisibleSetting(value))
            }
          />
        </Row>
        <Row
          title="外部からの録音操作"
          description="コマンドライン(--toggle-transcription など)やシグナル(SIGUSR1、SIGUSR2)で録音を開始・停止できるようにします。"
        >
          <Switch
            label="外部からの録音操作"
            checked={settings.allow_external_recording_control ?? false}
            onChange={(value) =>
              void change(() =>
                commands.changeAllowExternalRecordingControlSetting(value),
              )
            }
          />
        </Row>
      </Group>
      <Group label="テキストの入力">
        <Row title="貼り付け方法">
          <select
            aria-label="貼り付け方法"
            value={settings.paste_method ?? "ctrl_v"}
            onChange={(event) =>
              void change(() =>
                commands.changePasteMethodSetting(event.target.value),
              )
            }
          >
            <option value="ctrl_v">クリップボード経由</option>
            <option value="direct">直接入力</option>
            <option value="none">貼り付けない</option>
            {settings.paste_method &&
              !["ctrl_v", "direct", "none"].includes(settings.paste_method) && (
                <option value={settings.paste_method}>
                  既存の設定 ({settings.paste_method})
                </option>
              )}
          </select>
        </Row>
        <Row title="末尾にスペースを付ける">
          <Switch
            label="末尾にスペースを付ける"
            checked={settings.append_trailing_space ?? false}
            onChange={(value) =>
              void change(() =>
                commands.changeAppendTrailingSpaceSetting(value),
              )
            }
          />
        </Row>
      </Group>
    </div>
  );
}
